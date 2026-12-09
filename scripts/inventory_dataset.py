#!/usr/bin/env python3
"""Inventory the raw human recordings and emit the first project manifest.

The raw corpus is treated as read-only. Everything derived is written to:

    data/manifests/human_raw.csv
    reports/dataset_inventory.csv
    reports/dataset_inventory.json
    reports/dataset_inventory.md

Filename convention observed in the corpus is ``Surname_Name[_take].MOV.wav``.
A trailing ``_2`` / ``-2`` (1-2 digits, 1..20) is treated as a take index; the
rest is the speaker key. Speaker keys are normalised through
``configs/speakers.yaml``.

Usage:
    python3 -m scripts.inventory_dataset
    python3 -m scripts.inventory_dataset --data-dir /path/to/audio --hash
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.audio import iter_audio_files, probe_audio
from src.config import load_settings
from src.speakers import SpeakerRegistry, load_registry

_TAKE_RE = re.compile(r"^(?P<base>.+?)[_\-](?P<take>\d{1,2})$")
_PAREN_TAKE_RE = re.compile(r"^(?P<base>.+?)\s*\((?P<take>\d{1,2})\)$")
_UNPARSED_RE = re.compile(r"^img[_-]?\d+", re.IGNORECASE)


@dataclass
class AudioRecord:
    path: str  # relative to project root
    rel_path: str  # relative to the scanned data dir
    speaker_raw: str
    speaker_id: str
    take: int | None
    duration_s: float | None
    sample_rate: int | None
    channels: int | None
    codec: str | None
    size_bytes: int
    sha256: str | None = None


def slugify(text: str) -> str:
    """Lowercase, Unicode-aware identifier: punctuation -> underscores."""
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)
    return re.sub(r"_+", "_", text).strip("_")


def parse_speaker(stem: str) -> tuple[str, int | None]:
    """Split ``Surname_Name[-_take]`` or ``Surname_Name (take)`` into parts."""
    stem = re.sub(r"\.(mov|mp4|m4a)$", "", stem, flags=re.IGNORECASE).strip()
    for pattern in (_TAKE_RE, _PAREN_TAKE_RE):
        match = pattern.match(stem)
        if not match:
            continue
        take = int(match.group("take"))
        if 1 <= take <= 20:
            return match.group("base").strip(), take
    return stem, None


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _duration_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min_s": round(min(values), 3),
        "median_s": round(statistics.median(values), 3),
        "mean_s": round(statistics.fmean(values), 3),
        "max_s": round(max(values), 3),
    }


def summarize(records: list[AudioRecord], data_dir: Path) -> dict[str, Any]:
    durations = [r.duration_s for r in records if r.duration_s is not None]
    by_speaker: dict[str, list[AudioRecord]] = defaultdict(list)
    for record in records:
        by_speaker[record.speaker_id].append(record)

    multi_take = {
        speaker: sorted(r.take if r.take is not None else 999 for r in items)
        for speaker, items in by_speaker.items()
        if len(items) > 1
    }

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_dir": str(data_dir),
        "n_files": len(records),
        "n_speakers": len(by_speaker),
        "total_duration_h": round(sum(durations) / 3600, 3) if durations else 0.0,
        "total_size_gb": round(sum(r.size_bytes for r in records) / 1e9, 3),
        "duration_stats_s": _duration_stats(durations),
        "sample_rates": dict(Counter(r.sample_rate for r in records)),
        "channels": dict(Counter(r.channels for r in records)),
        "codecs": dict(Counter(r.codec or "unknown" for r in records)),
        "take_counts": dict(Counter(len(v) for v in by_speaker.values())),
        "speakers": {speaker: len(items) for speaker, items in sorted(by_speaker.items())},
        "multi_take_speakers": multi_take,
        "suspicious_speakers": sorted(
            {r.speaker_raw for r in records if _UNPARSED_RE.match(r.speaker_raw.strip())}
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Dataset inventory",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Scanned: `{summary['dataset_dir']}`",
        f"- Audio files: **{summary['n_files']}**",
        f"- Distinct speaker ids: **{summary['n_speakers']}**",
        f"- Total duration: **{summary['total_duration_h']} h**",
        f"- Total size: **{summary['total_size_gb']} GB**",
        "",
        "## Audio properties",
        "",
        "| property | distribution |",
        "| --- | --- |",
        f"| sample rate (Hz) | `{summary['sample_rates']}` |",
        f"| channels | `{summary['channels']}` |",
        f"| codec | `{summary['codecs']}` |",
        "",
        "## Speaker coverage",
        "",
        "| speaker | takes |",
        "| --- | --- |",
    ]
    for speaker, count in summary["speakers"].items():
        lines.append(f"| `{speaker}` | {count} |")

    lines += ["", "## Notes", ""]
    if summary["suspicious_speakers"]:
        lines.append(
            "- Filename could not be mapped to a student: "
            + ", ".join(f"`{s}`" for s in summary["suspicious_speakers"])
        )
    else:
        lines.append("- All filenames mapped to a speaker key.")
    if summary["multi_take_speakers"]:
        listed = ", ".join(f"`{s}`" for s in summary["multi_take_speakers"])
        lines.append(f"- Speakers with several takes: {listed}")
    lines.append(
        "- Review `configs/speakers.yaml` for spelling variants and consent "
        "flags before splitting."
    )
    lines.append("")
    return "\n".join(lines)


def build_inventory(
    data_dir: Path,
    manifests_dir: Path,
    reports_dir: Path,
    *,
    root: Path,
    do_hash: bool = False,
    aliases: dict[str, str] | None = None,
    registry: SpeakerRegistry | None = None,
) -> tuple[list[AudioRecord], dict[str, Any]]:
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory does not exist: {data_dir}")

    if registry is None:
        registry = SpeakerRegistry(aliases=aliases or {})

    records: list[AudioRecord] = []

    for path in iter_audio_files(data_dir):
        speaker_raw, take = parse_speaker(path.stem)
        speaker_key = slugify(speaker_raw)
        canonical = registry.canonical(speaker_key)
        speaker_id = slugify(canonical)

        try:
            project_rel = str(path.relative_to(root))
        except ValueError:
            project_rel = str(path)

        info = probe_audio(path)
        records.append(
            AudioRecord(
                path=project_rel,
                rel_path=str(path.relative_to(data_dir)),
                speaker_raw=speaker_raw,
                speaker_id=speaker_id,
                take=take,
                duration_s=info.get("duration_s"),
                sample_rate=info.get("sample_rate"),
                channels=info.get("channels"),
                codec=info.get("codec"),
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path) if do_hash else None,
            )
        )

    records.sort(
        key=lambda r: (
            r.speaker_id,
            r.take if r.take is not None else 0,
            r.rel_path,
        )
    )

    summary = summarize(records, data_dir)

    manifest_fields = [
        "path",
        "rel_path",
        "speaker_raw",
        "speaker_id",
        "take",
        "duration_s",
        "sample_rate",
        "channels",
        "codec",
        "size_bytes",
        "sha256",
    ]
    _write_csv(
        manifests_dir / "human_raw.csv",
        [asdict(record) for record in records],
        manifest_fields,
    )
    _write_csv(reports_dir / "dataset_inventory.csv", [asdict(r) for r in records], manifest_fields)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset_inventory.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "dataset_inventory.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )

    return records, summary


def print_summary(summary: dict[str, Any]) -> None:
    print(f"files        : {summary['n_files']}")
    print(f"speakers     : {summary['n_speakers']}")
    print(f"duration     : {summary['total_duration_h']} h")
    print(f"size         : {summary['total_size_gb']} GB")
    print(f"sample rates : {summary['sample_rates']}")
    print(f"channels     : {summary['channels']}")
    print(f"codecs       : {summary['codecs']}")
    print(f"multi-take   : {len(summary['multi_take_speakers'])} speakers")
    if summary["suspicious_speakers"]:
        print(f"unmapped     : {summary['suspicious_speakers']}")


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=settings.dataset_dir)
    parser.add_argument("--manifests-dir", type=Path, default=settings.manifests_dir)
    parser.add_argument("--reports-dir", type=Path, default=settings.reports_dir)
    parser.add_argument(
        "--speakers",
        type=Path,
        default=settings.root / "configs" / "speakers.yaml",
        help="speaker registry (aliases / consent / unassigned)",
    )
    parser.add_argument("--hash", action="store_true", help="compute SHA-256 per file")
    args = parser.parse_args(argv)

    registry = load_registry(args.speakers)
    records, summary = build_inventory(
        args.data_dir,
        args.manifests_dir,
        args.reports_dir,
        root=settings.root,
        do_hash=args.hash,
        registry=registry,
    )

    print_summary(summary)
    print(f"manifest : {args.manifests_dir / 'human_raw.csv'}")
    print(f"report   : {args.reports_dir / 'dataset_inventory.md'}")
    if not records:
        print("warning: no audio files found", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
