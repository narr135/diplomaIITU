#!/usr/bin/env python3
"""Export the final detector bundle to a self-contained ONNX model.

    python3 -m scripts.export_onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_settings
from src.export_onnx import export_bundle
from src.features.wavlm import DEFAULT_MODEL


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, default=settings.models_dir / "spoof_bundle.joblib"
    )
    parser.add_argument(
        "--output", type=Path, default=settings.models_dir / "spoof_bundle.onnx"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifests_dir / "segments_corpus_matched.csv",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--parity-chunks", type=int, default=3)
    args = parser.parse_args(argv)

    metadata = export_bundle(
        args.bundle,
        args.output,
        manifest_path=args.manifest,
        model_name=args.model,
        parity_chunks=args.parity_chunks,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
