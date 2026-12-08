#!/usr/bin/env python3
"""Per-file audio QA: channels, levels, silence and anomalies.

Read-only with respect to DATASET. Writes:

    reports/audio_qa.csv
    reports/audio_qa.md
    reports/audio_qa.json

The known corpus quirk is a silent left channel; QA confirms whether that holds
for every file and flags the rest (clipping, unusual sample rate, long silence).

Usage:
    python3 -m scripts.qa_audio
    python3 -m scripts.qa_audio --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.audio import channel_rms_dbfs, iter_audio_files, probe_audio, read_audio
from src.config import load_settings
from src.speakers import load_registry

SILENCE_DB = -45.0
SILENT_CHANNEL_DB = -60.0
FRAME_MS = 10


@dataclass
class QaRow:
    rel_path: str
    speaker_id: str
    unassigned: bool
    duration_s: float | None
    sample_rate: int | None
    channels: int | None
    codec: str | None
    active_channel: int | None
    channel_rms_db: str
    silent_channels: str
    peak: float
    dc_offset: float
    clip_fraction: float
    silence_ratio: float
    leading_silence_s: float
    trailing_silence_s: float
    flags: list[str] = field(default_factory=list)


def _round_list(values: list[float], digits: int = 2) -> list[float]:
    return [round(float(value), digits) for value in values]


def analyze_file(path: Path, data_dir: Path, speaker_id: str, unassigned: bool) -> QaRow:
    probe = probe_audio(path)
    samples, sample_rate = read_audio(path)
    rms_db = channel_rms_dbfs(samples)
    active_channel = int(np.argmax(rms_db))
    mono = samples[:, active_channel] if samples.ndim == 2 else samples

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    dc_offset = float(np.max(np.abs(np.mean(samples, axis=0)))) if samples.size else 0.0
    clip_fraction = float(np.mean(np.abs(samples) >= 0.999)) if samples.size else 0.0

    frame = max(1, int(round(sample_rate * FRAME_MS / 1000)))
    count = mono.size // frame
    if count:
        frames = mono[: count * frame].reshape(count, frame).astype(np.float64)
        energies = np.mean(np.square(frames), axis=1)
        db = 10.0 * np.log10(np.maximum(energies, 1e-24))
        silence_ratio = float(np.mean(db < SILENCE_DB))
        active = np.flatnonzero(db >= SILENCE_DB)
        if active.size:
            leading = float(active[0] * frame / sample_rate)
            trailing = float((mono.size - active[-1] * frame) / sample_rate)
        else:
            leading = float(mono.size / sample_rate)
            trailing = leading
    else:
        silence_ratio = 1.0
        leading = trailing = 0.0

    silent_channels = [index for index, value in enumerate(rms_db) if value < SILENT_CHANNEL_DB]
    flags: list[str] = []
    if unassigned:
        flags.append("unassigned_speaker")
    if silent_channels:
        flags.append("silent_channel")
    if probe.get("sample_rate") not in (None, 48000):
        flags.append("non_48k")
    if clip_fraction > 1e-4:
        flags.append("clipping")
    if silence_ratio > 0.65:
        flags.append("high_silence")
    if silence_ratio < 0.02:
        flags.append("low_silence")
    if peak < 0.01:
        flags.append("near_silent")
    if (probe.get("duration_s") or 0) < 30:
        flags.append("short")

    return QaRow(
        rel_path=str(path.relative_to(data_dir)),
        speaker_id=speaker_id,
        unassigned=unassigned,
        duration_s=probe.get("duration_s"),
        sample_rate=probe.get("sample_rate"),
        channels=probe.get("channels"),
        codec=probe.get("codec"),
        active_channel=active_channel,
        channel_rms_db=json.dumps(_round_list(rms_db)),
        silent_channels=json.dumps(silent_channels),
        peak=round(peak, 4),
        dc_offset=round(dc_offset, 6),
        clip_fraction=round(clip_fraction, 8),
        silence_ratio=round(silence_ratio, 4),
        leading_silence_s=round(leading, 2),
        trailing_silence_s=round(trailing, 2),
        flags=flags,
    )


def summarize(rows: list[QaRow]) -> dict[str, object]:
    durations = [row.duration_s for row in rows if row.duration_s]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_files": len(rows),
        "total_duration_h": round(sum(durations) / 3600, 3) if durations else 0.0,
        "sample_rates": dict(Counter(row.sample_rate for row in rows)),
        "channel_counts": dict(Counter(row.channels for row in rows)),
        "active_channel_counts": dict(Counter(row.active_channel for row in rows)),
        "files_with_silent_channel": sum("silent_channel" in row.flags for row in rows),
        "flag_counts": dict(Counter(flag for row in rows for flag in row.flags)),
        "silence_ratio": {
            "min": round(min(row.silence_ratio for row in rows), 3),
            "median": round(statistics.median(row.silence_ratio for row in rows), 3),
            "max": round(max(row.silence_ratio for row in rows), 3),
        },
    }


def render_markdown(rows: list[QaRow], summary: dict[str, object]) -> str:
    lines = [
        "# Audio QA",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Files: **{summary['n_files']}**",
        f"- Duration: **{summary['total_duration_h']} h**",
        f"- Sample rates: `{summary['sample_rates']}`",
        f"- Channels: `{summary['channel_counts']}`",
        f"- Files with a silent channel: **{summary['files_with_silent_channel']}**",
        f"- Flag counts: `{summary['flag_counts']}`",
        "",
        "## Files with flags",
        "",
        "| file | speaker | flags | silence | peak |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        if not row.flags:
            continue
        lines.append(
            f"| `{row.rel_path}` | `{row.speaker_id}` | {', '.join(row.flags)} "
            f"| {row.silence_ratio:.2f} | {row.peak:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=settings.dataset_dir)
    parser.add_argument("--reports-dir", type=Path, default=settings.reports_dir)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    registry = load_registry()
    files = list(iter_audio_files(args.data_dir))
    if args.limit:
        files = files[: args.limit]

    rows: list[QaRow] = []
    for index, path in enumerate(files, start=1):
        from scripts.inventory_dataset import parse_speaker, slugify

        speaker_raw, _ = parse_speaker(path.stem)
        speaker_id = registry.canonical(slugify(speaker_raw))
        unassigned = registry.is_unassigned(speaker_id)
        rows.append(analyze_file(path, args.data_dir, speaker_id, unassigned))
        print(f"[{index}/{len(files)}] {path.name}")

    summary = summarize(rows)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = list(asdict(rows[0]).keys()) if rows else []
    if rows:
        with (args.reports_dir / "audio_qa.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                payload = asdict(row)
                payload["flags"] = ";".join(row.flags)
                writer.writerow(payload)
    (args.reports_dir / "audio_qa.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "files": [
                    {**asdict(row), "flags": row.flags}
                    for row in rows
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.reports_dir / "audio_qa.md").write_text(render_markdown(rows, summary), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
