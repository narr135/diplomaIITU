"""Segment feature tables and CSV/JSON export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.analysis.feature_export import (
    build_feature_table,
    build_time_series,
    export_feature_bundle,
    parse_questions,
)


def _speech() -> dict[str, object]:
    return {
        "words": [
            {"word": "hello", "start": 0.2, "end": 0.6},
            {"word": "and", "start": 2.0, "end": 2.3},
            {"word": "world", "start": 5.0, "end": 5.5},
        ],
        "pauses": {
            "events": [{"start": 2.3, "end": 5.0, "duration_s": 2.7}],
        },
        "fillers": {"events": [{"text": "um", "start": 0.1}]},
        "repetitions": {
            "events": [
                {"type": "immediate", "text": "and and", "start": 2.0},
                {"type": "self_correction", "text": "i mean", "start": 5.0},
            ]
        },
    }


def _acoustic() -> dict[str, object]:
    return {
        "pitch": {
            "contour": {
                "times": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                "hz": [120.0, 122.0, None, 130.0, 128.0, None, 125.0, 126.0, 130.0, 132.0, 131.0],
            }
        },
        "energy": {
            "contour": {
                "times": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                "db": [-20.0, -19.0, -30.0, -18.0, -17.0, -35.0, -20.0, -19.0, -18.0, -17.0, -16.0],
            }
        },
    }


def test_parse_questions_accepts_three_or_two_columns() -> None:
    questions = parse_questions("Q1 | 0 | 1.5\n2.0, 3.0\n# comment")
    assert [item["id"] for item in questions] == ["Q1", "Q2"]
    assert questions[1]["start_s"] == 2.0
    assert questions[1]["end_s"] == 3.0


def test_parse_questions_rejects_bad_rows() -> None:
    with pytest.raises(ValueError):
        parse_questions("bad | row")
    with pytest.raises(ValueError):
        parse_questions("Q1 | nope | 2")


def test_feature_table_has_all_required_units() -> None:
    rows = build_feature_table(
        _speech(), _acoustic(), 10.0, parse_questions("Q1 | 0 | 1\nQ2 | 3 | 4")
    )
    kinds = {str(row["kind"]) for row in rows}

    assert "response" in kinds
    assert {"position", "window", "pre_pause", "post_pause", "answer"} <= kinds
    assert any(row["segment_id"] == "window_5_000" for row in rows)
    assert any(row["segment_id"] == "window_10_000" for row in rows)
    assert any(row["segment_id"] == "window_20_000" for row in rows)

    response = next(row for row in rows if row["kind"] == "response")
    assert response["wpm"] > 0
    assert response["pause_ratio"] > 0
    assert response["f0_median_hz"] is not None
    assert response["fillers"] == 1
    assert response["repetitions"] == 1
    assert response["self_corrections"] == 1
    assert response["stumbles"] >= 2

    answers = [row for row in rows if row["kind"] == "answer"]
    assert answers[0]["response_latency_s"] == 1.0
    assert answers[1]["response_latency_s"] == 1.0


def test_time_series_and_export_bundle(tmp_path: Path) -> None:
    report = {
        "duration_s": 10.0,
        "speech": _speech(),
        "acoustic": _acoustic(),
        "features": build_feature_table(_speech(), _acoustic(), 10.0),
        "meta": {"source": "unit.wav"},
    }
    series = build_time_series(_acoustic(), _speech(), 10.0)
    assert series
    assert {"time_s", "f0_hz", "intensity_db", "speech", "pause"} <= set(series[0])

    paths = export_feature_bundle(report, tmp_path)
    assert paths["features_csv"].exists()
    assert paths["features_json"].exists()
    assert paths["time_series_csv"].exists()
    assert paths["time_series_json"].exists()
    assert paths["archive"].exists()

    with paths["features_csv"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    payload = json.loads(paths["features_json"].read_text(encoding="utf-8"))
    assert payload["features"]
    assert payload["metadata"]["egemaps_included"] is False


def test_egemaps_requires_audio(tmp_path: Path) -> None:
    report = {
        "duration_s": 10.0,
        "speech": _speech(),
        "acoustic": _acoustic(),
        "features": build_feature_table(_speech(), _acoustic(), 10.0),
        "meta": {},
    }
    with pytest.raises(ValueError, match="audio path"):
        export_feature_bundle(report, tmp_path, include_egemaps=True)
