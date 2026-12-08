"""Evaluate a scorer with a leakage-checked split protocol.

Examples::

    python3 -m src.eval.run \
        --manifest data/manifests/segments_slice.csv \
        --features data/features/egemaps_slice.parquet \
        --model svm --protocol speaker_cv

    python3 -m src.eval.run \
        --manifest data/manifests/segments_slice.csv \
        --features data/features/lfcc_slice.npz \
        --model gmm --protocol speaker_cv

Outputs land in ``reports/eval_<feature>_<model>_<protocol>/``:

    metrics.json   pooled segment- and recording-level EER, CIs, AUC, min-DCF
    per_fold.csv   one row per fold
    scores.csv     per-segment scores (for error analysis)
    det.png        DET curve
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_settings
from src.eval import metrics
from src.eval.protocol import Fold, assert_no_group_leakage, build_folds, load_manifest
from src.eval.report import write_outputs
from src.models import GmmScorer, LinearScorer, SvmScorer


def _stats_matrix(
    manifest: pd.DataFrame, features_path: Path
) -> tuple[pd.DataFrame, np.ndarray, list[str], int]:
    features = pd.read_parquet(features_path)
    if "segment_id" not in features.columns:
        raise ValueError(f"{features_path} has no 'segment_id' column")
    merged = manifest.merge(features, on="segment_id", how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("no segment ids overlap between manifest and features")

    columns = [column for column in features.columns if column != "segment_id"]
    matrix = merged[columns].to_numpy(dtype=np.float64)
    finite = np.isfinite(matrix)
    non_finite = int((~finite).sum())
    if non_finite:
        matrix = np.where(finite, matrix, 0.0)
    return merged.reset_index(drop=True), matrix, columns, non_finite


def _frames_list(
    manifest: pd.DataFrame, features_path: Path
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    data = np.load(features_path, allow_pickle=False)
    ids = data["segment_ids"].astype(str)
    offsets = data["offsets"].astype(np.int64)
    frames = data["frames"]

    lookup = {segment_id: index for index, segment_id in enumerate(ids)}
    kept = manifest[manifest["segment_id"].isin(lookup)].reset_index(drop=True)
    if kept.empty:
        raise ValueError("no segment ids overlap between manifest and frame features")
    items = [frames[offsets[lookup[sid]] : offsets[lookup[sid] + 1]] for sid in kept["segment_id"]]
    return kept, items


def _score_folds(
    frame: pd.DataFrame,
    folds: list[Fold],
    fit_fn,
    score_fn,
) -> tuple[np.ndarray, list[str]]:
    labels = frame["label"].to_numpy()
    scores = np.full(len(frame), np.nan)
    skipped: list[str] = []
    for fold in folds:
        if (
            np.unique(labels[fold.train]).size < 2
            or np.unique(labels[fold.test]).size < 2
        ):
            skipped.append(fold.name)
            continue
        fit_fn(fold.train)
        scores[fold.test] = score_fn(fold.test)
    return scores, skipped


def _per_fold_rows(
    frame: pd.DataFrame, folds: list[Fold], scores: np.ndarray
) -> list[dict[str, object]]:
    labels = frame["label"].to_numpy()
    rows: list[dict[str, object]] = []
    for fold in folds:
        test_scores = scores[fold.test]
        available = np.isfinite(test_scores)
        row: dict[str, object] = {
            "fold": fold.name,
            "n_train": fold.n_train,
            "n_test": fold.n_test,
            "n_scored": int(available.sum()),
        }
        test_labels = labels[fold.test][available]
        if np.unique(test_labels).size < 2:
            row["status"] = "skipped_single_class"
        else:
            row.update(asdict(metrics.eer(test_scores[available], test_labels)))
            row["status"] = "ok"
        rows.append(row)
    return rows


def _summarize(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    protocol: str,
    model: str,
    feature: str,
    manifest_path: Path,
    features_path: Path,
    skipped: list[str],
    bootstrap: int,
    seed: int,
    confidence: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    valid = np.isfinite(scores)
    if not valid.any():
        raise ValueError("no segments were scored")

    pool = frame.loc[valid].copy()
    pool["score"] = scores[valid]

    segment_result = metrics.eer(pool["score"], pool["label"])
    segment_low, segment_high = metrics.cluster_bootstrap_ci(
        pool["score"],
        pool["label"],
        pool["group_id"],
        n_boot=bootstrap,
        seed=seed,
        confidence=confidence,
    )

    recordings = pool.groupby("recording_id", as_index=False).agg(
        score=("score", "mean"),
        label=("label", "first"),
        group_id=("group_id", "first"),
        generator=("generator", "first"),
        n_segments=("score", "size"),
    )
    recording_result = metrics.eer(recordings["score"], recordings["label"])
    recording_low, recording_high = metrics.cluster_bootstrap_ci(
        recordings["score"],
        recordings["label"],
        recordings["group_id"],
        n_boot=bootstrap,
        seed=seed,
        confidence=confidence,
    )

    summary: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": protocol,
        "model": model,
        "feature": feature,
        "manifest": str(manifest_path),
        "features": str(features_path),
        "n_segments": int(valid.sum()),
        "n_recordings": int(recordings.shape[0]),
        "n_groups": int(pool["group_id"].nunique()),
        "generators": {
            str(name): int(count)
            for name, count in pool["generator"].value_counts().items()
        },
        "attack_generators": sorted(set(pool["generator"].astype(str)) - {"human"}),
        "class_balance": {
            "bonafide": int((pool["label"] == 0).sum()),
            "spoof": int((pool["label"] == 1).sum()),
        },
        "skipped_folds": skipped,
        "segment_level": {
            **asdict(segment_result),
            "eer_ci95": [segment_low, segment_high],
        },
        "recording_level": {
            **asdict(recording_result),
            "eer_ci95": [recording_low, recording_high],
        },
    }
    return summary, pool


def run_evaluation(
    manifest_path: Path,
    features_path: Path,
    *,
    model: str,
    protocol: str,
    output_dir: Path,
    feature_name: str | None = None,
    bootstrap: int = 1000,
    seed: int = 1337,
    confidence: float = 0.95,
) -> dict[str, object]:
    manifest = load_manifest(manifest_path)
    feature_name = feature_name or features_path.stem.split("_")[0]

    non_finite = 0
    if model in {"svm", "linear"}:
        frame, matrix, _, non_finite = _stats_matrix(manifest, features_path)
        folds = build_folds(frame, protocol)
        assert_no_group_leakage(frame, folds)
        scorer = SvmScorer() if model == "svm" else LinearScorer()
        scores, skipped = _score_folds(
            frame,
            folds,
            fit_fn=lambda index: scorer.fit(matrix[index], frame["label"].to_numpy()[index]),
            score_fn=lambda index: scorer.score(matrix[index]),
        )
    elif model == "gmm":
        frame, items = _frames_list(manifest, features_path)
        folds = build_folds(frame, protocol)
        assert_no_group_leakage(frame, folds)
        scorer = GmmScorer(random_state=seed)
        labels = frame["label"].to_numpy()
        scores, skipped = _score_folds(
            frame,
            folds,
            fit_fn=lambda index: scorer.fit(
                [items[i] for i in index], labels[index]
            ),
            score_fn=lambda index: scorer.score([items[i] for i in index]),
        )
    else:
        raise ValueError(f"unknown model: {model}")

    per_fold = _per_fold_rows(frame, folds, scores)
    summary, pool = _summarize(
        frame,
        scores,
        protocol=protocol,
        model=model,
        feature=feature_name,
        manifest_path=manifest_path,
        features_path=features_path,
        skipped=skipped,
        bootstrap=bootstrap,
        seed=seed,
        confidence=confidence,
    )
    if non_finite:
        summary["non_finite_features"] = non_finite

    det = metrics.det_curve(pool["score"], pool["label"])
    write_outputs(
        output_dir,
        summary=summary,
        per_fold=per_fold,
        scores=pool.reset_index(drop=True),
        det=det,
        title=f"{feature_name} + {model} / {protocol}",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifests_dir / "segments_slice.csv",
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", choices=["svm", "linear", "gmm"], required=True)
    parser.add_argument("--protocol", choices=["speaker_cv", "logo"], default="speaker_cv")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--feature-name", default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args(argv)

    feature_name = args.feature_name or args.features.stem.split("_")[0]
    manifest_tag = args.manifest.stem.removeprefix("segments_")
    output_dir = args.output or (
        settings.reports_dir
        / f"eval_{manifest_tag}_{feature_name}_{args.model}_{args.protocol}"
    )
    summary = run_evaluation(
        args.manifest,
        args.features,
        model=args.model,
        protocol=args.protocol,
        output_dir=output_dir,
        feature_name=feature_name,
        bootstrap=args.bootstrap,
        seed=args.seed,
        confidence=args.confidence,
    )

    segment = summary["segment_level"]
    recording = summary["recording_level"]
    print(
        json.dumps(
            {
                "output": str(output_dir),
                "segments": summary["n_segments"],
                "segment_eer": round(segment["eer"], 4),  # type: ignore[index]
                "segment_eer_ci95": segment["eer_ci95"],  # type: ignore[index]
                "recording_eer": round(recording["eer"], 4),  # type: ignore[index]
                "recording_eer_ci95": recording["eer_ci95"],  # type: ignore[index]
                "skipped_folds": summary["skipped_folds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
