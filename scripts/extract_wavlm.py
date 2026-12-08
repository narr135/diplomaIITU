#!/usr/bin/env python3
"""Extract frozen WavLM embeddings for a segment manifest.

    python3 -m scripts.extract_wavlm \
        --manifest data/manifests/segments_corpus_matched.csv

    python3 -m scripts.extract_wavlm --manifest ... --limit 20 --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_settings
from src.features.wavlm import DEFAULT_MODEL, extract_wavlm


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifests_dir / "segments_corpus_matched.csv",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = settings.root / manifest_path
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    output = args.output or (
        settings.data_dir / "features" / f"wavlm_{manifest_path.stem}.parquet"
    )
    if output.exists() and not args.force:
        print(f"exists (use --force to rebuild): {output}")
        return 0

    import torch

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    frame = extract_wavlm(
        pd.read_csv(manifest_path),
        output,
        root=settings.root,
        model_name=args.model,
        device=device,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    summary = {
        "segments": int(len(frame)),
        "dims": int(frame.shape[1] - 1),
        "model": args.model,
        "device": device,
        "output": str(output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
