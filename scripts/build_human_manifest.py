#!/usr/bin/env python3
"""Build the canonical recording manifest and speaker-disjoint CV folds.

Input : data/manifests/human_raw.csv (from scripts.inventory_dataset)
Output: data/manifests/human.csv

Columns: recording_id, path, rel_path, speaker_id, speaker_raw, take,
duration_s, sample_rate, channels, consent, unassigned, split, fold.

Unassigned recordings (camera filenames) get ``split=exclude`` and ``fold=-1``
so they never leak into a CV split before someone identifies them.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from src.config import load_settings
from src.speakers import SpeakerRegistry, load_registry

FOLDS = 5
SEED = 1337


def _recording_id(rel_path: str) -> str:
    from scripts.inventory_dataset import slugify

    stem = Path(rel_path).stem
    stem = re.sub(r"\.(mov|mp4|m4a)$", "", stem, flags=re.IGNORECASE)
    return slugify(stem)


def assign_folds(speakers: list[str], folds: int = FOLDS, seed: int = SEED) -> dict[str, int]:
    ordered = sorted(set(speakers))
    random.Random(seed).shuffle(ordered)
    return {speaker: index % folds for index, speaker in enumerate(ordered)}


def build_manifest(
    raw_manifest: Path,
    output: Path,
    registry: SpeakerRegistry,
    *,
    folds: int = FOLDS,
    seed: int = SEED,
) -> dict[str, object]:
    if not raw_manifest.exists():
        raise FileNotFoundError(
            f"{raw_manifest} not found; run `python3 -m scripts.inventory_dataset` first"
        )

    with raw_manifest.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))

    rows = []
    for row in raw_rows:
        canonical = registry.canonical(row["speaker_id"])
        unassigned = registry.is_unassigned(canonical) or registry.is_unassigned(row["speaker_id"])
        rows.append(
            {
                "recording_id": _recording_id(row["rel_path"]),
                "path": row["path"],
                "rel_path": row["rel_path"],
                "speaker_id": canonical,
                "speaker_raw": row["speaker_raw"],
                "take": row.get("take", ""),
                "duration_s": row.get("duration_s", ""),
                "sample_rate": row.get("sample_rate", ""),
                "channels": row.get("channels", ""),
                "consent": registry.has_consent(canonical),
                "unassigned": unassigned,
                "split": "exclude" if unassigned else "cv",
                "fold": -1,
            }
        )

    # Guarantee unique recording ids (defensive; filenames are currently unique).
    seen: Counter[str] = Counter()
    for row in rows:
        base = row["recording_id"]
        seen[base] += 1
        if seen[base] > 1:
            row["recording_id"] = f"{base}_{seen[base]}"

    assigned_speakers = sorted(
        {row["speaker_id"] for row in rows if not row["unassigned"]}
    )
    folds_map = assign_folds(assigned_speakers, folds=folds, seed=seed)
    for row in rows:
        if not row["unassigned"]:
            row["fold"] = folds_map[row["speaker_id"]]

    rows.sort(key=lambda row: (row["speaker_id"], row["recording_id"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "recording_id",
        "path",
        "rel_path",
        "speaker_id",
        "speaker_raw",
        "take",
        "duration_s",
        "sample_rate",
        "channels",
        "consent",
        "unassigned",
        "split",
        "fold",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    fold_sizes = Counter(row["fold"] for row in rows if row["fold"] >= 0)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_recordings": len(rows),
        "n_speakers": len(assigned_speakers),
        "n_unassigned": sum(1 for row in rows if row["unassigned"]),
        "folds": folds,
        "seed": seed,
        "recordings_per_fold": dict(sorted(fold_sizes.items())),
        "speakers_per_fold": dict(
            sorted(Counter(folds_map.values()).items())
        ),
        "no_consent": sorted(
            {row["speaker_id"] for row in rows if not row["consent"]}
        ),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, default=settings.manifests_dir / "human_raw.csv"
    )
    parser.add_argument("--output", type=Path, default=settings.manifests_dir / "human.csv")
    parser.add_argument("--speakers", type=Path, default=settings.root / "configs" / "speakers.yaml")
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    registry = load_registry(args.speakers)
    summary = build_manifest(
        args.raw, args.output, registry, folds=args.folds, seed=args.seed
    )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "human_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"manifest: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
