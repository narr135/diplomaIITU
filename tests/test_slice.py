"""Thin-slice assembly: exclusion filtering and deterministic caps."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.build_slice import build_slice, cap_per_key, load_segments


def _rows(speaker: str, generator: str, count: int, **extra: object) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(count):
        row: dict[str, object] = {
            "segment_id": f"{speaker}_{generator}_{index}",
            "recording_id": f"{speaker}_{generator}",
            "path": f"{speaker}.wav",
            "speaker_id": speaker,
            "label": 0 if generator == "human" else 1,
            "split": "cv",
            "fold": 0,
            "start_s": float(index),
            "end_s": float(index) + 1.0,
            "generator": generator,
            "group_id": speaker,
            "channel": "clean",
            "duration_s": 1.0,
            "speech_ratio": 1.0,
            "rms_dbfs": -20.0,
        }
        row.update(extra)
        rows.append(row)
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_segments_excludes_unassigned(tmp_path: Path) -> None:
    path = tmp_path / "segments.csv"
    _write(
        path,
        [
            {
                "segment_id": "s0",
                "recording_id": "r0",
                "path": "a.wav",
                "speaker_id": "a",
                "label": 0,
                "split": "cv",
                "fold": 0,
                "start_s": 0.0,
                "end_s": 4.0,
            },
            {
                "segment_id": "s1",
                "recording_id": "r1",
                "path": "b.wav",
                "speaker_id": "b",
                "label": 0,
                "split": "exclude",
                "fold": -1,
                "start_s": 0.0,
                "end_s": 4.0,
            },
        ],
    )

    frame = load_segments(path)
    assert frame["segment_id"].tolist() == ["s0"]
    assert frame["group_id"].tolist() == ["a"]
    assert frame["generator"].tolist() == ["human"]


def test_cap_per_key_is_deterministic_and_balanced() -> None:
    frame = pd.DataFrame(
        {
            "segment_id": [f"s{index}" for index in range(20)],
            "speaker_id": ["a"] * 10 + ["b"] * 10,
        }
    )

    first = cap_per_key(frame, "speaker_id", 3, seed=1337)
    second = cap_per_key(frame, "speaker_id", 3, seed=1337)

    assert first["segment_id"].tolist() == second["segment_id"].tolist()
    assert first.groupby("speaker_id").size().tolist() == [3, 3]


def test_build_slice_merges_generators_and_keeps_group_ids() -> None:
    human = pd.DataFrame(_rows("human_a", "human", 4) + _rows("human_b", "human", 4))
    cloned = pd.DataFrame(_rows("clone_a", "xtts_v2", 4, group_id="human_a"))
    synthetic = pd.DataFrame(_rows("piper_x", "piper", 4))

    combined = build_slice(
        human,
        [cloned, synthetic],
        max_human_per_speaker=2,
        max_synthetic_per_recording=2,
    )

    assert len(combined) == 2 * 2 + 2 + 2
    assert combined["generator"].value_counts().to_dict() == {
        "human": 4,
        "xtts_v2": 2,
        "piper": 2,
    }
    clone_rows = combined[combined["generator"] == "xtts_v2"]
    assert set(clone_rows["group_id"]) == {"human_a"}
    assert combined["segment_id"].is_unique


def test_build_slice_applies_one_cap_per_manifest() -> None:
    human = pd.DataFrame(_rows("human_a", "human", 4))
    piper = pd.DataFrame(_rows("piper_x", "piper", 6))
    clone = pd.DataFrame(_rows("clone_a", "xtts_v2", 6, group_id="human_a"))

    combined = build_slice(
        human,
        [clone, piper],
        max_human_per_speaker=0,
        max_synthetic_per_recording=[3, 2],
    )

    assert combined["generator"].value_counts().to_dict() == {
        "human": 4,
        "xtts_v2": 3,
        "piper": 2,
    }

    with pytest.raises(ValueError):
        build_slice(
            human,
            [clone, piper],
            max_synthetic_per_recording=[1],
        )
