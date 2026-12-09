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


def _calibration(
    settings, feature: str, model: str
) -> dict[str, float] | None:
    prefixes = {
        ("wavlm", "linear"): "eval_corpus_matched_wavlm_linear",
        ("egemaps", "svm"): "eval_corpus_matched_egemaps_svm",
    }
    prefix = prefixes.get((feature, model))
    if prefix is None:
        return None
    frames = []
    for protocol in ("speaker_cv", "logo"):
        path = settings.reports_dir / f"{prefix}_{protocol}" / "scores.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return None
    scores = np.concatenate([frame["score"].to_numpy(dtype=np.float64) for frame in frames])
    labels = np.concatenate([frame["label"].to_numpy(dtype=np.int64) for frame in frames])
    if np.unique(labels).size < 2:
        return None

    from sklearn.linear_model import LogisticRegression

    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(scores.reshape(-1, 1), labels)
    return {
        "a": float(calibrator.coef_[0][0]),
        "b": float(calibrator.intercept_[0]),
        "n": int(scores.size),
    }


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
    calibration = _calibration(settings, args.feature, args.model)
    predictor = SpoofPredictor(
        feature=args.feature,
        scorer=scorer,
        threshold=float(result.threshold),
        scale=max(scale, 1e-6),
        calibration=calibration,
        metadata={
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "manifest": str(args.manifest),
            "features": str(args.features),
            "model": args.model,
            "n_segments": int(matrix.shape[0]),
            "train_eer": round(float(result.eer), 4),
            "calibration": calibration,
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
                "calibration": calibration,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
