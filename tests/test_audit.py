"""Manifest audit: leakage, label and path checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.audit_slice import audit


def _write(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row(segment: str, group: str, generator: str, label: int, fold: int, path: str) -> dict[str, object]:
    return {
        "segment_id": segment,
        "recording_id": f"rec_{segment}",
        "path": path,
        "label": label,
        "fold": fold,
        "group_id": group,
        "generator": generator,
        "speaker_id": group,
    }


def test_audit_accepts_clean_manifest(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "ok.csv",
        [
            _row("h0", "a", "human", 0, 0, "ok.csv"),
            _row("s0", "piper_x", "piper", 1, 0, "ok.csv"),
            _row("h1", "b", "human", 0, 1, "ok.csv"),
            _row("s1", "piper_y", "piper", 1, 1, "ok.csv"),
        ],
    )

    report = audit(csv, root=tmp_path)

    assert report["ok"] is True
    assert report["checks"]["label_mismatches"] == 0
    assert report["generators"] == {"human": 2, "piper": 2}


def test_audit_flags_group_span_and_wrong_label(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "bad.csv",
        [
            _row("h0", "a", "human", 0, 0, "bad.csv"),
            _row("h1", "a", "human", 0, 1, "bad.csv"),  # same group, two folds
            _row("s0", "piper_x", "piper", 0, 0, "bad.csv"),  # spoof labelled bonafide
        ],
    )

    report = audit(csv, root=tmp_path)

    assert report["ok"] is False
    assert report["checks"]["groups_spanning_folds"] == 1
    assert report["checks"]["label_mismatches"] == 1
