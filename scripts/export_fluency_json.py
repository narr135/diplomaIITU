#!/usr/bin/env python3
"""Export the fluency classifier to a small numpy JSON bundle.

Production does not install scikit-learn, so the dashboard uses this JSON
backend. Run in the dev image after training.

    python3 -m scripts.export_fluency_json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from src.config import load_settings


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=settings.models_dir / "fluency_bundle.joblib"
    )
    parser.add_argument(
        "--output", type=Path, default=settings.models_dir / "fluency_bundle.json"
    )
    args = parser.parse_args(argv)

    payload = joblib.load(args.input)
    pipeline = payload["pipeline"]
    scaler = pipeline.named_steps.get("standardscaler")
    classifier = pipeline.named_steps.get("logisticregression")
    if scaler is None or classifier is None:
        raise SystemExit("the fluency bundle is not a StandardScaler + LogisticRegression pipeline")

    bundle = {
        "feature_names": payload.get("feature_names"),
        "classes": [str(value) for value in classifier.classes_],
        "mean": [float(value) for value in scaler.mean_],
        "scale": [float(value) for value in scaler.scale_],
        "coef": np.asarray(classifier.coef_, dtype=float).tolist(),
        "intercept": [float(value) for value in classifier.intercept_],
        "metadata": payload.get("metadata", {}),
    }
    args.output.write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "features": len(bundle["mean"]),
                "classes": bundle["classes"],
                "bytes": args.output.stat().st_size,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
