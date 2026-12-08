"""End-to-end evaluation of the linear (embedding) path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.run import run_evaluation


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    rows = []
    features = []
    for group_index, group in enumerate(["a", "b", "c", "d"]):
        fold = group_index // 2
        for label in (0, 1):
            for segment in range(6):
                segment_id = f"{group}_{label}_{segment}"
                rows.append(
                    {
                        "segment_id": segment_id,
                        "recording_id": f"{group}_{label}",
                        "speaker_id": group,
                        "group_id": group,
                        "generator": "human" if label == 0 else "xtts_v2",
                        "label": label,
                        "split": "cv",
                        "fold": fold,
                    }
                )
                offset = 0.0 if label == 0 else 5.0
                features.append(
                    {
                        "segment_id": segment_id,
                        "f0": offset + 0.05 * segment,
                        "f1": offset - 0.03 * segment,
                    }
                )

    manifest = tmp_path / "segments_unit.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    stats = tmp_path / "features_unit.parquet"
    pd.DataFrame(features).to_parquet(stats, index=False)
    return manifest, stats


def test_linear_model_scores_embeddings_end_to_end(tmp_path: Path) -> None:
    manifest, stats = _fixture(tmp_path)

    summary = run_evaluation(
        manifest,
        stats,
        model="linear",
        protocol="speaker_cv",
        output_dir=tmp_path / "report",
        bootstrap=20,
    )

    assert summary["n_segments"] == 48
    assert summary["segment_level"]["eer"] == 0.0  # type: ignore[index]
    assert (tmp_path / "report" / "metrics.json").exists()
    assert (tmp_path / "report" / "det.png").exists()
    assert np.isfinite(summary["segment_level"]["auc"])  # type: ignore[index]
