#!/usr/bin/env python3
"""Collect room tone from the human recordings into a reusable noise bank.

The bank is used to degrade synthetic speech with the same kind of background
noise as the student files. Chunks are tagged with their speaker and fold so a
synthetic clip can pull noise from *other* folds only.

Usage::

    python3 -m scripts.build_noise_bank
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_settings
from src.preprocess.channel import build_noise_bank, save_noise_bank


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifests_dir / "human.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.data_dir / "channel" / "noise_bank.npz",
    )
    parser.add_argument("--max-chunks", type=int, default=240)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)

    manifest = pd.read_csv(args.manifest)
    bank = build_noise_bank(
        manifest,
        settings.processed_dir / "16k",
        max_total=args.max_chunks,
        seed=args.seed,
    )
    save_noise_bank(args.output, bank)

    summary = {
        "chunks": int(bank["chunks"].shape[0]),
        "chunk_seconds": round(bank["chunks"].shape[1] / int(bank["sample_rate"]), 2),
        "speakers": int(pd.Series(bank["groups"]).nunique()),
        "folds": sorted(int(value) for value in set(bank["folds"].tolist())),
        "bytes": int(args.output.stat().st_size),
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
