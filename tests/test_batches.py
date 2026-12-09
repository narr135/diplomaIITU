"""Per-batch EER breakdown from a synthetic score dump."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.summarize_batches import summarize


def test_batch_breakdown(tmp_path: Path) -> None:
    human = pd.DataFrame(
        [
            {"recording_id": "a", "rel_path": "AUDIO1/a.wav", "speaker_id": "a"},
            {"recording_id": "b", "rel_path": "AUDIO2/b.wav", "speaker_id": "b"},
        ]
    )
    human_path = tmp_path / "human.csv"
    human.to_csv(human_path, index=False)

    report = tmp_path / "eval_test"
    report.mkdir()
    (report / "metrics.json").write_text(
        json.dumps({"protocol": "speaker_cv", "model": "linear", "feature": "wavlm"}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "recording_id": ["a", "a", "b", "b", "clone_a", "clone_a", "clone_b", "clone_b"],
            "group_id": ["a", "a", "b", "b", "a", "a", "b", "b"],
            "generator": ["human", "human", "human", "human", "xtts_v2", "xtts_v2", "xtts_v2", "xtts_v2"],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
            "score": [-2.0, -2.0, -2.0, -2.0, 2.0, 2.0, 2.0, 2.0],
        }
    ).to_csv(report / "scores.csv", index=False)

    frame = summarize([report], human_path)
    pooled = frame[frame["generator"] == "all"]

    assert set(pooled["batch"]) == {"AUDIO1", "AUDIO2", "all"}
    assert (pooled["eer"] == 0.0).all()
    assert pooled.loc[pooled["batch"] == "AUDIO2", "n_spoof"].item() == 2
