#!/usr/bin/env python3
"""Assemble the thin evaluation slice from human and synthetic segments.

The slice is capped per group so the harness can be exercised in minutes:

    --max-human-per-speaker    segments kept per human speaker
    --max-synthetic-per-recording  segments kept per generated recording

Every synthetic source file is expected to carry ``group_id`` already (for a
cloned voice that is the *source speaker*, so cloned speech can never sit on
the opposite side of a speaker-disjoint split).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import load_settings

REQUIRED = [
    "segment_id",
    "recording_id",
    "path",
    "speaker_id",
    "label",
    "split",
    "fold",
    "start_s",
    "end_s",
]
OUTPUT_COLUMNS = [
    *REQUIRED,
    "group_id",
    "generator",
    "channel",
    "duration_s",
    "speech_ratio",
    "rms_dbfs",
]


def load_segments(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if "group_id" not in frame.columns:
        frame["group_id"] = frame["speaker_id"]
    if "generator" not in frame.columns:
        frame["generator"] = "human"
    if "channel" not in frame.columns:
        frame["channel"] = frame["generator"].astype(str).map(
            lambda value: "human" if value == "human" else "clean"
        )
    for column in ("duration_s", "speech_ratio", "rms_dbfs"):
        if column not in frame.columns:
            frame[column] = ""
    # Excluded (unassigned) recordings never enter any split.
    frame = frame[frame["split"].astype(str) != "exclude"]
    frame = frame[frame["fold"].astype(int) >= 0]
    return frame.reset_index(drop=True)


def cap_per_key(frame: pd.DataFrame, key: str, limit: int, seed: int) -> pd.DataFrame:
    if limit is None or limit <= 0 or frame.empty:
        return frame
    shuffled = frame.sample(frac=1.0, random_state=seed)
    capped = shuffled.groupby(key, group_keys=False).head(limit)
    return capped.sort_values("segment_id").reset_index(drop=True)


def build_slice(
    human: pd.DataFrame,
    synthetic: list[pd.DataFrame],
    *,
    max_human_per_speaker: int = 10,
    max_synthetic_per_recording: int | list[int] = 10,
    seed: int = 1337,
) -> pd.DataFrame:
    if isinstance(max_synthetic_per_recording, int):
        caps = [max_synthetic_per_recording] * len(synthetic)
    else:
        caps = list(max_synthetic_per_recording)
    if len(caps) != len(synthetic):
        raise ValueError(
            "max_synthetic_per_recording must be one value or one per synthetic manifest"
        )

    parts = [cap_per_key(human, "speaker_id", max_human_per_speaker, seed)]
    for frame, cap in zip(synthetic, caps, strict=True):
        parts.append(cap_per_key(frame, "recording_id", cap, seed))
    combined = pd.concat(parts, ignore_index=True)
    combined = combined[OUTPUT_COLUMNS]
    return combined.sort_values("segment_id").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--human",
        type=Path,
        default=settings.manifests_dir / "segments_human.csv",
    )
    parser.add_argument(
        "--synthetic",
        type=Path,
        nargs="*",
        default=[],
        help="synthetic segment manifests (piper, xtts, ...)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.manifests_dir / "segments_slice.csv",
    )
    parser.add_argument("--max-human-per-speaker", type=int, default=10)
    parser.add_argument(
        "--max-synthetic-per-recording",
        type=int,
        nargs="+",
        default=[10],
        help="one value for all synthetic manifests, or one per manifest",
    )
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)

    human = load_segments(args.human)
    synthetic = [load_segments(path) for path in args.synthetic]
    caps = args.max_synthetic_per_recording
    if len(caps) == 1:
        caps = caps * len(synthetic)
    combined = build_slice(
        human,
        synthetic,
        max_human_per_speaker=args.max_human_per_speaker,
        max_synthetic_per_recording=caps,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)

    counts = combined.groupby(["generator", "label"]).size().to_dict()
    print(f"segments: {len(combined)}")
    print(f"by generator/label: {counts}")
    print(f"speakers: {combined['group_id'].nunique()}  folds: "
          f"{sorted(int(value) for value in combined['fold'].unique() if int(value) >= 0)}")
    print(f"output  : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
