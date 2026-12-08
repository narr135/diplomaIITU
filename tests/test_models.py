"""Scorer behaviour on trivially separable data."""

from __future__ import annotations

import numpy as np

from src.models import GmmScorer, LinearScorer, SvmScorer


def _separable() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    bonafide = rng.normal(0.0, 0.3, (40, 2))
    spoof = rng.normal(4.0, 0.3, (40, 2))
    features = np.vstack([bonafide, spoof])
    labels = np.repeat([0, 1], 40)
    return features, labels


def _assert_ordering(scorer, features, labels) -> None:
    scorer.fit(features, labels)
    scores = scorer.score(features)
    assert scores.shape == (len(features),)
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


def test_svm_separates_classes() -> None:
    features, labels = _separable()
    _assert_ordering(SvmScorer(), features, labels)


def test_linear_separates_classes() -> None:
    features, labels = _separable()
    _assert_ordering(LinearScorer(), features, labels)


def test_gmm_separates_frame_classes() -> None:
    rng = np.random.default_rng(1)
    frames = [
        rng.normal(0.0, 0.2, (60, 4)).astype(np.float32) for _ in range(20)
    ] + [rng.normal(5.0, 0.2, (60, 4)).astype(np.float32) for _ in range(20)]
    labels = np.repeat([0, 1], 20)
    scorer = GmmScorer(n_components=2, max_iter=50)

    scorer.fit(frames, labels)
    scores = scorer.score(frames)

    assert scores[labels == 1].mean() > scores[labels == 0].mean()
