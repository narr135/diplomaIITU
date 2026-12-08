"""Metrics and split-protocol behaviour (no audio, no models)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval.metrics import cluster_bootstrap_ci, det_curve, eer
from src.eval.protocol import (
    assert_no_group_leakage,
    build_folds,
    leave_one_generator_folds,
    load_manifest,
    speaker_cv_folds,
)


def test_eer_is_zero_for_perfect_separation() -> None:
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    result = eer(scores, labels)
    assert result.eer == pytest.approx(0.0)
    assert result.auc == pytest.approx(1.0)
    assert result.min_dcf == pytest.approx(0.0)


def test_eer_is_one_for_inverted_scores() -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 50)
    # Perfectly inverted: bonafide scored high, spoof scored low.
    scores = np.where(labels == 0, rng.uniform(0.5, 1.0, 100), rng.uniform(0.0, 0.5, 100))
    result = eer(scores, labels)
    assert result.eer > 0.9
    assert result.auc < 0.1


def test_eer_known_crossing() -> None:
    scores = [0.1, 0.2, 0.15, 0.3]
    labels = [0, 0, 1, 1]
    result = eer(scores, labels)
    assert result.eer == pytest.approx(0.5)
    assert result.threshold == pytest.approx(0.2)
    assert result.far == pytest.approx(0.5)
    assert result.frr == pytest.approx(0.5)
    assert result.auc == pytest.approx(0.75)


def test_eer_requires_both_classes() -> None:
    with pytest.raises(ValueError):
        eer([0.1, 0.2], [0, 0])


def test_bootstrap_ci_is_ordered_and_in_range() -> None:
    rng = np.random.default_rng(3)
    groups = np.repeat([f"speaker_{i}" for i in range(12)], 4)
    labels = np.tile([0, 1, 0, 1], 12)
    scores = labels * 0.6 + rng.normal(0.0, 0.7, labels.size)
    low, high = cluster_bootstrap_ci(scores, labels, groups, n_boot=200, seed=1)
    assert 0.0 <= low <= high <= 1.0


def test_det_curve_is_monotone_in_threshold() -> None:
    scores = [0.1, 0.4, 0.35, 0.8, 0.9, 0.2]
    labels = [0, 0, 1, 1, 1, 0]
    far, frr = det_curve(scores, labels)
    assert far.size == frr.size > 0
    assert np.all(np.diff(far) <= 1e-12)
    assert np.all(np.diff(frr) >= -1e-12)


def _manifest_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_id": [f"seg_{i}" for i in range(8)],
            "recording_id": [f"rec_{i // 2}" for i in range(8)],
            "speaker_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "group_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "generator": ["human", "human", "piper", "piper", "human", "human", "xtts_v2", "xtts_v2"],
            "label": [0, 0, 1, 1, 0, 0, 1, 1],
            "split": ["cv"] * 8,
            "fold": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )


def test_speaker_cv_folds_are_disjoint_and_complete() -> None:
    frame = _manifest_frame()
    folds = speaker_cv_folds(frame)
    assert [fold.name for fold in folds] == ["fold_0", "fold_1"]
    assert_no_group_leakage(frame, folds)
    for fold in folds:
        assert np.intersect1d(fold.train, fold.test).size == 0
        assert np.union1d(fold.train, fold.test).size == len(frame)


def test_leakage_check_catches_shared_group() -> None:
    from src.eval.protocol import Fold

    frame = pd.DataFrame(
        {
            "segment_id": ["a1", "a2", "b1", "b2"],
            "speaker_id": ["a", "a", "b", "b"],
            "group_id": ["a", "a", "b", "b"],
            "label": [0, 1, 0, 1],
            "fold": [0, 0, 1, 1],
        }
    )
    leaking = Fold(name="bad", train=np.array([0, 2]), test=np.array([1, 3]))
    with pytest.raises(ValueError, match="leak"):
        assert_no_group_leakage(frame, [leaking])


def test_logo_holds_out_one_generator_and_keeps_bonafide() -> None:
    frame = _manifest_frame()
    folds = leave_one_generator_folds(frame)
    # Need at least two attack generators; each generator is held out once.
    assert [fold.name for fold in folds] == ["logo_piper_fold_0", "logo_xtts_v2_fold_1"]
    generators = frame["generator"].astype(str).to_numpy()
    for fold in folds:
        test_generators = set(generators[fold.test])
        assert "human" in test_generators
        assert test_generators - {"human"}
        assert_no_group_leakage(frame, [fold])
    assert "piper" not in set(generators[folds[0].train])
    assert "xtts_v2" not in set(generators[folds[1].train])


def test_load_manifest_drops_excluded_and_unfolded(tmp_path: Path) -> None:
    path = tmp_path / "segments.csv"
    rows = [
        {"segment_id": "s1", "label": 0, "speaker_id": "a", "fold": 0, "split": "cv"},
        {"segment_id": "s2", "label": 1, "speaker_id": "b", "fold": 1, "split": "cv"},
        {"segment_id": "s3", "label": 0, "speaker_id": "c", "fold": -1, "split": "exclude"},
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    frame = load_manifest(path)
    assert frame["segment_id"].tolist() == ["s1", "s2"]
    assert "group_id" in frame.columns
    assert build_folds(frame, "speaker_cv")[0].name == "fold_0"


def test_det_plot_handles_extreme_rates(tmp_path: Path) -> None:
    from src.eval.report import _plot_det

    output = tmp_path / "det.png"
    _plot_det(
        output,
        np.asarray([0.0, 0.001, 0.05, 0.5, 1.0]),
        np.asarray([1.0, 0.2, 0.05, 0.001, 0.0]),
        "unit test",
    )

    assert output.exists()
    assert output.stat().st_size > 0
