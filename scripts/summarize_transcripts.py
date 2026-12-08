#!/usr/bin/env python3
"""Summarise the transcription run and freeze the M2 artefacts.

Reads ``data/processed/transcripts/**/*.json`` and writes:

    reports/transcripts_summary.json
    reports/transcripts_summary.csv

This is a read-only check over existing outputs; it never touches the audio.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from src.config import load_settings

LOW_CONFIDENCE = 0.5
LOW_CONFIDENCE_FRACTION = 0.30
FIELDS = [
    "recording_id",
    "speaker_id",
    "language",
    "duration_s",
    "n_words",
    "words_per_min",
    "low_confidence_fraction",
    "empty_text",
]


def load_records(directory: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(directory.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        words = payload.get("words") or []
        low = [word for word in words if float(word.get("probability", 1.0)) < LOW_CONFIDENCE]
        duration = float(payload.get("duration_s") or 0.0)
        rows.append(
            {
                "recording_id": payload.get("recording_id", path.stem),
                "speaker_id": payload.get("speaker_id", path.parent.name),
                "language": payload.get("language"),
                "duration_s": round(duration, 3),
                "n_words": int(payload.get("n_words") or len(words)),
                "words_per_min": round(len(words) / (duration / 60), 2) if duration else 0.0,
                "low_confidence_fraction": (
                    round(len(low) / len(words), 4) if words else 0.0
                ),
                "empty_text": not (payload.get("text") or "").strip(),
            }
        )
    return rows


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    durations = [float(row["duration_s"]) for row in rows]
    words = [int(row["n_words"]) for row in rows]
    rates = [float(row["words_per_min"]) for row in rows if float(row["words_per_min"]) > 0]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_recordings": len(rows),
        "languages": dict(Counter(str(row["language"]) for row in rows)),
        "all_english": all(row["language"] == "en" for row in rows),
        "empty_texts": sum(bool(row["empty_text"]) for row in rows),
        "total_speech_h": round(sum(durations) / 3600, 3) if durations else 0.0,
        "words": {
            "min": min(words) if words else 0,
            "median": int(statistics.median(words)) if words else 0,
            "max": max(words) if words else 0,
            "total": sum(words),
        },
        "words_per_min": {
            "min": round(min(rates), 1) if rates else 0.0,
            "median": round(statistics.median(rates), 1) if rates else 0.0,
            "max": round(max(rates), 1) if rates else 0.0,
        },
        "low_confidence": [
            {
                "recording_id": row["recording_id"],
                "speaker_id": row["speaker_id"],
                "fraction": row["low_confidence_fraction"],
            }
            for row in rows
            if float(row["low_confidence_fraction"]) > LOW_CONFIDENCE_FRACTION
        ],
    }


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcripts",
        type=Path,
        default=settings.processed_dir / "transcripts",
        help="directory with per-recording transcript JSON files",
    )
    parser.add_argument("--reports-dir", type=Path, default=settings.reports_dir)
    args = parser.parse_args(argv)

    rows = load_records(args.transcripts)
    if not rows:
        print(f"no transcripts found under {args.transcripts}")
        return 1

    summary = summarize(rows)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "transcripts_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.reports_dir / "transcripts_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
