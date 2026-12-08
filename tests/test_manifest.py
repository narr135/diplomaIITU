"""Canonical manifest + speaker-disjoint fold assignment."""

from __future__ import annotations

import csv
from pathlib import Path

from scripts.build_human_manifest import assign_folds, build_manifest
from src.speakers import SpeakerRegistry


def _write_raw(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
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
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def test_folds_are_deterministic_and_balanced() -> None:
    speakers = [f"speaker_{index}" for index in range(10)]
    first = assign_folds(speakers, folds=5, seed=1337)
    second = assign_folds(list(reversed(speakers)), folds=5, seed=1337)
    assert first == second
    assert sorted(first.values()).count(0) == 2


def test_manifest_applies_aliases_and_excludes(tmp_path: Path) -> None:
    raw = tmp_path / "human_raw.csv"
    _write_raw(
        raw,
        [
            {"path": "DATASET/a.wav", "rel_path": "a.wav", "speaker_raw": "A", "speaker_id": "a"},
            {"path": "DATASET/b.wav", "rel_path": "b.wav", "speaker_raw": "B", "speaker_id": "b"},
            {"path": "DATASET/img_1.wav", "rel_path": "img_1.wav", "speaker_raw": "IMG_1", "speaker_id": "img_1"},
            {"path": "DATASET/a_2.wav", "rel_path": "a_2.wav", "speaker_raw": "A", "speaker_id": "a", "take": "2"},
        ],
    )
    registry = SpeakerRegistry(
        aliases={"a": "speaker_a"},
        unassigned=frozenset({"img_1"}),
    )

    output = tmp_path / "human.csv"
    summary = build_manifest(raw, output, registry, folds=2, seed=1)

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    by_id = {row["recording_id"]: row for row in rows}
    assert by_id["a"]["speaker_id"] == "speaker_a"
    assert by_id["a_2"]["speaker_id"] == "speaker_a"
    assert by_id["img_1"]["split"] == "exclude"
    assert by_id["img_1"]["fold"] == "-1"
    assert by_id["a"]["fold"] == by_id["a_2"]["fold"]
    assert summary["n_speakers"] == 2
    assert summary["n_unassigned"] == 1
