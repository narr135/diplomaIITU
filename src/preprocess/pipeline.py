"""Normalise, VAD and segment the human recordings.

Reads ``data/manifests/human.csv`` (from scripts.build_human_manifest) and
writes:

    data/processed/16k/<speaker_id>/<recording_id>.wav
    data/manifests/segments_human.csv
    reports/preprocess_summary.{json,md}

Segments are stored as offsets into the normalised full-length WAV rather than
cut into thousands of files; the training loader slices windows on the fly.

Usage:
    python3 -m src.preprocess.pipeline
    python3 -m src.preprocess.pipeline --limit 3 --force
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from src.audio import read_audio
from src.config import Settings, load_settings
from src.preprocess.normalize import (
    DEFAULT_TARGET_SR,
    normalize_file,
)
from src.preprocess.segment import (
    DEFAULT_HOP_S,
    DEFAULT_MIN_SPEECH_RATIO,
    DEFAULT_WINDOW_S,
    segment_speech,
)
from src.preprocess.vad import detect_speech

SEGMENT_FIELDS = [
    "segment_id",
    "recording_id",
    "path",
    "speaker_id",
    "generator",
    "label",
    "split",
    "fold",
    "start_s",
    "end_s",
    "duration_s",
    "speech_ratio",
    "rms_dbfs",
    "consent",
]


@dataclass
class PipelineSummary:
    n_recordings: int
    n_processed: int
    n_reused: int
    n_segments: int
    segment_hours: float
    window_s: float
    hop_s: float
    min_speech_ratio: float
    vad_method: str


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _segment_rows(
    row: dict[str, str],
    audio_path: Path,
    settings: Settings,
    *,
    window_s: float,
    hop_s: float,
    min_speech_ratio: float,
    vad_method: str,
) -> list[dict[str, object]]:
    samples, sample_rate = read_audio(audio_path)
    mono = samples[:, 0] if samples.ndim == 2 else samples
    regions = detect_speech(mono, sample_rate, method=vad_method)
    segments = segment_speech(
        mono,
        sample_rate,
        regions,
        window_s=window_s,
        hop_s=hop_s,
        min_speech_ratio=min_speech_ratio,
    )
    rel_audio = str(audio_path.relative_to(settings.root))
    rows: list[dict[str, object]] = []
    for segment in segments:
        rows.append(
            {
                "segment_id": f"{row['recording_id']}_{int(round(segment.start_s * 1000)):07d}",
                "recording_id": row["recording_id"],
                "path": rel_audio,
                "speaker_id": row["speaker_id"],
                "generator": "human",
                "label": 0,
                "split": row["split"],
                "fold": int(row["fold"]),
                "start_s": round(segment.start_s, 3),
                "end_s": round(segment.end_s, 3),
                "duration_s": round(segment.duration_s, 3),
                "speech_ratio": round(segment.speech_ratio, 4),
                "rms_dbfs": round(segment.rms_dbfs, 2),
                "consent": row["consent"],
            }
        )
    return rows


def run_pipeline(
    settings: Settings,
    *,
    manifest_path: Path | None = None,
    output_path: Path | None = None,
    limit: int | None = None,
    force: bool = False,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    min_speech_ratio: float = DEFAULT_MIN_SPEECH_RATIO,
    vad_method: str = "energy",
    target_sr: int = DEFAULT_TARGET_SR,
) -> PipelineSummary:
    manifest_path = manifest_path or settings.manifests_dir / "human.csv"
    output_path = output_path or settings.manifests_dir / "segments_human.csv"

    rows = read_manifest(manifest_path)
    if limit:
        rows = rows[:limit]

    all_segments: list[dict[str, object]] = []
    processed = reused = 0

    for row in tqdm(rows, desc="preprocess", unit="file"):
        source = settings.root / row["path"]
        destination = (
            settings.processed_dir
            / f"{target_sr // 1000}k"
            / row["speaker_id"]
            / f"{row['recording_id']}.wav"
        )
        if destination.exists() and not force:
            reused += 1
        else:
            normalize_file(source, destination, target_sr=target_sr)
            processed += 1
        all_segments.extend(
            _segment_rows(
                row,
                destination,
                settings,
                window_s=window_s,
                hop_s=hop_s,
                min_speech_ratio=min_speech_ratio,
                vad_method=vad_method,
            )
        )

    all_segments.sort(key=lambda item: (str(item["speaker_id"]), str(item["recording_id"]), item["start_s"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SEGMENT_FIELDS)
        writer.writeheader()
        writer.writerows(all_segments)

    total_seconds = sum(float(item["duration_s"]) for item in all_segments)
    summary = PipelineSummary(
        n_recordings=len(rows),
        n_processed=processed,
        n_reused=reused,
        n_segments=len(all_segments),
        segment_hours=round(total_seconds / 3600, 3),
        window_s=window_s,
        hop_s=hop_s,
        min_speech_ratio=min_speech_ratio,
        vad_method=vad_method,
    )

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "preprocess_summary.json").write_text(
        json.dumps(
            {
                **summary.__dict__,
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "segments_per_fold": dict(
                    sorted(Counter(int(item["fold"]) for item in all_segments).items())
                ),
                "segments_per_speaker": dict(
                    sorted(Counter(str(item["speaker_id"]) for item in all_segments).items())
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (settings.reports_dir / "preprocess_summary.md").write_text(
        "\n".join(
            [
                "# Preprocessing summary",
                "",
                f"- Recordings: **{summary.n_recordings}**",
                f"- Normalised this run: **{summary.n_processed}**",
                f"- Reused existing: **{summary.n_reused}**",
                f"- Segments: **{summary.n_segments}**",
                f"- Segment hours: **{summary.segment_hours}**",
                f"- Window / hop: **{summary.window_s}s / {summary.hop_s}s**",
                f"- Min speech ratio: **{summary.min_speech_ratio}**",
                f"- VAD: `{summary.vad_method}`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return summary


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-normalise existing WAVs")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--hop", type=float, default=DEFAULT_HOP_S)
    parser.add_argument("--min-speech-ratio", type=float, default=DEFAULT_MIN_SPEECH_RATIO)
    parser.add_argument("--vad", choices=["energy", "silero"], default="energy")
    args = parser.parse_args(argv)

    summary = run_pipeline(
        settings,
        manifest_path=args.manifest,
        output_path=args.output,
        limit=args.limit,
        force=args.force,
        window_s=args.window,
        hop_s=args.hop,
        min_speech_ratio=args.min_speech_ratio,
        vad_method=args.vad,
    )
    print(json.dumps(summary.__dict__, indent=2))
    print(f"segments: {args.output or settings.manifests_dir / 'segments_human.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
