#!/usr/bin/env python3
"""Transcribe normalised recordings with faster-whisper.

Writes one JSON per recording plus a CSV index:

    data/processed/transcripts/<speaker_id>/<recording_id>.json
    data/manifests/transcripts.csv

Transcripts are needed twice: as the text condition for matched TTS clones and
as the linguistic feature module.

Usage:
    python3 -m scripts.transcribe --model tiny.en --limit 2
    python3 -m scripts.transcribe --model large-v3
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from src.asr import transcribe_recording
from src.audio import read_audio
from src.config import load_settings
from src.preprocess.normalize import resample_audio

TRANSCRIPT_FIELDS = [
    "recording_id",
    "speaker_id",
    "split",
    "fold",
    "duration_s",
    "language",
    "n_words",
    "text",
]


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=settings.manifests_dir / "human.csv")
    parser.add_argument("--audio-root", type=Path, default=settings.processed_dir / "16k")
    parser.add_argument(
        "--output-dir", type=Path, default=settings.processed_dir / "transcripts"
    )
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--language", default="en")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-unassigned", action="store_true")
    args = parser.parse_args(argv)

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not args.include_unassigned:
        rows = [row for row in rows if row["split"] != "exclude"]
    if args.limit:
        rows = rows[: args.limit]

    from faster_whisper import WhisperModel

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    index: list[dict[str, object]] = []
    for row in tqdm(rows, desc="transcribe", unit="file"):
        audio_path = args.audio_root / row["speaker_id"] / f"{row['recording_id']}.wav"
        if not audio_path.exists():
            audio_path = settings.root / row["path"]
        destination = args.output_dir / row["speaker_id"] / f"{row['recording_id']}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists() and not args.force:
            payload = json.loads(destination.read_text(encoding="utf-8"))
        else:
            samples, sample_rate = read_audio(audio_path)
            mono = samples[:, 0] if samples.ndim == 2 else samples
            if sample_rate != 16000:
                mono = resample_audio(mono, sample_rate, 16000)
            payload = transcribe_recording(model, mono, language=args.language)
            payload["recording_id"] = row["recording_id"]
            payload["speaker_id"] = row["speaker_id"]
            payload["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            destination.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        index.append(
            {
                "recording_id": row["recording_id"],
                "speaker_id": row["speaker_id"],
                "split": row["split"],
                "fold": row["fold"],
                "duration_s": payload.get("duration_s", ""),
                "language": payload.get("language", ""),
                "n_words": payload.get("n_words", 0),
                "text": payload.get("text", ""),
            }
        )

    output_csv = settings.manifests_dir / "transcripts.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRANSCRIPT_FIELDS)
        writer.writeheader()
        writer.writerows(index)

    print(f"transcribed: {len(index)}")
    print(f"index      : {output_csv}")
    print(f"json       : {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
