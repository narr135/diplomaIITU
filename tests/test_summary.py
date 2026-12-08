"""Cross-report summary: pooled and per-generator rows."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.summarize_evaluations import summarize


def test_summarize_reads_pooled_and_generator_rows(tmp_path: Path) -> None:
    report = tmp_path / "eval_unit"
    report.mkdir()
    metrics = {
        "manifest": "data/manifests/segments_unit.csv",
        "feature": "egemaps",
        "model": "svm",
        "protocol": "speaker_cv",
        "segment_level": {
            "eer": 0.1,
            "eer_ci95": [0.05, 0.2],
            "n_bonafide": 2,
            "n_spoof": 4,
            "auc": 0.9,
            "min_dcf": 0.3,
        },
        "recording_level": {
            "eer": 0.0,
            "eer_ci95": [0.0, 0.0],
            "n_bonafide": 2,
            "n_spoof": 4,
            "auc": 1.0,
            "min_dcf": 0.0,
        },
    }
    (report / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    pd.DataFrame(
        {
            "score": [0.1, 0.2, 0.8, 0.9, 0.85, 0.95],
            "label": [0, 0, 1, 1, 1, 1],
            "generator": ["human", "human", "piper", "piper", "xtts_v2", "xtts_v2"],
            "group_id": ["a", "b", "p", "p", "x", "x"],
        }
    ).to_csv(report / "scores.csv", index=False)

    frame = summarize(tmp_path, bootstrap=20)

    assert set(frame["level"]) == {"segment", "recording"}
    assert set(frame["scope"]) == {
        "pooled",
        "generator:piper",
        "generator:xtts_v2",
    }
    assert (frame["slice"] == "unit").all()
    assert sorted(frame.loc[frame["scope"] == "pooled", "eer"].tolist()) == [0.0, 0.1]
