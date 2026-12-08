#!/usr/bin/env python3
"""Train a final scorer on all data and save it for offline inference.

    python3 -m scripts.train_final --manifest data/manifests/segments_corpus_matched.csv \
        --features data/features/egemaps_segments_corpus_matched.parquet \
        --model svm --feature egemaps
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_settings
from src.eval.metrics import eer
from src.eval.protocol import load_manifest
from src.inference import SpoofPredictor, save_predictor
from src.models import LinearScorer, SvmScorer


def _matrix(manifest: pd.DataFrame, features_path: Path) -> np.ndarray:
    features = pd.read_parquet(features_path)
    merged = manifest.merge(features, on="segment_id", how="inner", validate="one_to_one")
    columns = [column for column in features.columns if column != "segment_id"]
    values = merged[columns].to_numpy(dtype=np.float64)
    return np.where(np.isfinite(values), values, 0.0)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path,
        default=settings.manifests_dir / "segments_corpus_matched.csv",
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", choices=["svm", "linear"], default="svm")
    parser.add_argument("--feature", choices=["egemaps", "wavlm"], default="egemaps")
    parser.add_argument(
        "--output", type=Path, default=settings.models_dir / "spoof_bundle.joblib"
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    matrix = _matrix(manifest, args.features)
    labels = manifest["label"].to_numpy(dtype=np.int64)
    if matrix.shape[0] != labels.size:
        raise ValueError("feature rows and manifest labels do not align")

    scorer = SvmScorer() if args.model == "svm" else LinearScorer()
    scorer.fit(matrix, labels)
    scores = scorer.score(matrix)
    result = eer(scores, labels)
    scale = float(np.std(scores))
    predictor = SpoofPredictor(
        feature=args.feature,
        scorer=scorer,
        threshold=float(result.threshold),
        scale=max(scale, 1e-6),
        metadata={
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "manifest": str(args.manifest),
            "features": str(args.features),
            "model": args.model,
            "n_segments": int(matrix.shape[0]),
            "train_eer": round(float(result.eer), 4),
            "warning": "training-set EER is optimistic; use the CV reports for results",
        },
    )
    save_predictor(args.output, predictor)
    stale_onnx = args.output.with_suffix(".onnx")
    for stale in (stale_onnx, stale_onnx.with_suffix(".onnx.json")):
        stale.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "segments": int(matrix.shape[0]),
                "train_eer": round(float(result.eer), 4),
                "threshold": round(float(result.threshold), 4),
                "scale": round(float(scale), 4),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
