#!/usr/bin/env python3
"""Score one recording with the offline spoof detector.

    python3 -m scripts.predict --input sample.wav
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.pipeline import load_audio
from src.config import load_settings
from src.inference import load_predictor


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=settings.models_dir / "spoof_bundle.joblib"
    )
    args = parser.parse_args(argv)

    if not args.model.exists():
        raise FileNotFoundError(
            f"missing model bundle: {args.model}; run scripts.train_final first"
        )
    if not args.input.exists():
        raise FileNotFoundError(args.input)

    predictor = load_predictor(args.model)
    samples = load_audio(args.input)
    result = predictor.predict_waveform(samples)
    payload = {
        "input": str(args.input),
        "feature": result["feature"],
        "decision": result["decision"],
        "probability": result["probability"],
        "score": result["score"],
        "threshold": result["threshold"],
        "n_windows": result["n_windows"],
        "quality": result["quality"],
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
