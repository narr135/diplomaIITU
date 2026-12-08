#!/usr/bin/env python3
"""Extract features for a segment manifest.

    python3 -m scripts.extract_features --feature egemaps \
        --manifest data/manifests/segments_slice.csv

    python3 -m scripts.extract_features --feature lfcc \
        --manifest data/manifests/segments_slice.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import load_settings
from src.features.egemaps import extract_egemaps
from src.features.lfcc import extract_lfcc_frames


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifests_dir / "segments_slice.csv",
    )
    parser.add_argument("--feature", choices=["egemaps", "lfcc"], required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = settings.root / manifest_path
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    suffix = ".parquet" if args.feature == "egemaps" else ".npz"
    output = args.output or (
        settings.data_dir / "features" / f"{args.feature}_{manifest_path.stem}{suffix}"
    )
    if output.suffix != suffix:
        output = output.with_suffix(suffix)

    if output.exists() and not args.force:
        print(f"exists (use --force to rebuild): {output}")
        return 0

    frame = pd.read_csv(manifest_path)
    if args.feature == "egemaps":
        result = extract_egemaps(
            frame, output, root=settings.root, workers=args.workers
        )
        print(f"segments: {len(result)}  dims: {result.shape[1] - 1}")
    else:
        stats = extract_lfcc_frames(
            frame, output, root=settings.root, workers=args.workers
        )
        print(f"segments: {stats['segments']}  frames: {stats['frames']}  dims: {stats['dim']}")
    print(f"output  : {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
