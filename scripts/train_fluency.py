#!/usr/bin/env python3
"""Train the fluency-level head on Speechocean762 features.

    python3 -m scripts.train_fluency

Speaker-grouped 5-fold CV compares a logistic and a gradient-boosted model;
the better one is refit on all data and saved for the dashboard.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.fluency import (
    FEATURE_NAMES,
    FluencyModel,
    level_from_score,
    save_model,
    save_numpy_model,
)
from src.config import load_settings


def _pipeline(kind: str):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0, max_iter=3000, class_weight="balanced", random_state=1337
            ),
        )
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_depth=3,
        class_weight="balanced",
        random_state=1337,
    )


def _evaluate(kind: str, X, y, groups) -> dict[str, object]:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold

    folds = GroupKFold(n_splits=5)
    accuracies: list[float] = []
    f1s: list[float] = []
    predictions = np.empty(y.shape[0], dtype=object)
    for train, test in folds.split(X, y, groups):
        pipeline = _pipeline(kind)
        pipeline.fit(X[train], y[train])
        predicted = pipeline.predict(X[test])
        predictions[test] = predicted
        accuracies.append(float(accuracy_score(y[test], predicted)))
        f1s.append(float(f1_score(y[test], predicted, average="macro")))
    labels = sorted(set(y.tolist()))
    matrix = confusion_matrix(y, predictions, labels=labels)
    return {
        "kind": kind,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "confusion": {"labels": labels, "matrix": matrix.tolist()},
    }


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/external/speechocean762/features.parquet"),
    )
    parser.add_argument(
        "--output", type=Path, default=settings.models_dir / "fluency_bundle.joblib"
    )
    args = parser.parse_args(argv)

    frame = pd.read_parquet(args.features).dropna(subset=["level"])
    if frame.empty:
        raise ValueError("no labeled fluency rows")
    frame = frame.assign(level=frame["fluency"].map(level_from_score))
    X = frame[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = frame["level"].astype(str).to_numpy()
    groups = frame["speaker"].astype(str).to_numpy()

    majority = float(pd.Series(y).value_counts(normalize=True).max())
    results = [_evaluate(kind, X, y, groups) for kind in ("logistic", "hgb")]
    best = max(results, key=lambda result: float(result["macro_f1_mean"]))
    pipeline = _pipeline(str(best["kind"]))
    pipeline.fit(X, y)

    metadata = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": str(args.features),
        "n_clips": int(len(frame)),
        "n_speakers": int(frame["speaker"].nunique()),
        "levels": frame["level"].value_counts().to_dict(),
        "majority_baseline": round(majority, 4),
        "cv": results,
        "selected": best["kind"],
        "note": "Read-sentence corpus; treat the level as a proxy on spontaneous speech.",
    }
    model = FluencyModel(
        pipeline=pipeline, feature_names=list(FEATURE_NAMES), metadata=metadata
    )
    save_model(args.output, model)
    json_path = save_numpy_model(args.output.with_suffix(".json"), model)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "json_output": str(json_path) if json_path else None,
                "selected": best["kind"],
                "cv_accuracy": round(float(best["accuracy_mean"]), 4),
                "cv_macro_f1": round(float(best["macro_f1_mean"]), 4),
                "majority_baseline": round(majority, 4),
                "levels": metadata["levels"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
