"""Detection metrics for the spoofing detector.

Conventions:

- label ``0`` = bonafide, label ``1`` = spoof
- a **higher** score means *more likely spoof*

Everything works on plain numpy arrays, so the module is unit-testable without
audio, models or scikit-learn.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EerResult:
    eer: float
    threshold: float
    far: float
    frr: float
    auc: float
    min_dcf: float
    dcf_threshold: float
    n_bonafide: int
    n_spoof: int


def _as_arrays(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != targets.shape:
        raise ValueError(f"scores and labels differ in length: {values.shape} vs {targets.shape}")
    if not np.all(np.isin(targets, (0, 1))):
        raise ValueError("labels must be 0 (bonafide) or 1 (spoof)")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    return values, targets


def roc_curves(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(thresholds, far, frr)`` ordered by increasing threshold.

    ``far`` is the fraction of bonafide trials scored at or above the
    threshold (false accepts); ``frr`` is the fraction of spoof trials scored
    below it (false rejects).
    """
    values, targets = _as_arrays(scores, labels)
    n_bonafide = int((targets == 0).sum())
    n_spoof = int((targets == 1).sum())
    if n_bonafide == 0 or n_spoof == 0:
        raise ValueError("need at least one bonafide and one spoof sample")

    thresholds = np.unique(values)
    bonafide = np.sort(values[targets == 0])
    spoof = np.sort(values[targets == 1])

    far = (n_bonafide - np.searchsorted(bonafide, thresholds, side="left")) / n_bonafide
    frr = np.searchsorted(spoof, thresholds, side="left") / n_spoof
    return thresholds, far, frr


def _interpolate_crossing(
    thresholds: np.ndarray, far: np.ndarray, frr: np.ndarray
) -> tuple[float, float, float, float]:
    """Return ``(threshold, far, frr)`` where ``far == frr`` by interpolation."""
    diff = far - frr
    for index in range(diff.size):
        if diff[index] == 0.0:
            return (
                float(thresholds[index]),
                float(far[index]),
                float(frr[index]),
                float(far[index]),
            )
        if index + 1 < diff.size and diff[index] > 0.0 >= diff[index + 1]:
            span = diff[index] - diff[index + 1]
            ratio = diff[index] / span if span else 0.5
            threshold = thresholds[index] + ratio * (thresholds[index + 1] - thresholds[index])
            far_at = far[index] + ratio * (far[index + 1] - far[index])
            frr_at = frr[index] + ratio * (frr[index + 1] - frr[index])
            return float(threshold), float(far_at), float(frr_at), float((far_at + frr_at) / 2)

    # No sign change (e.g. all scores identical): fall back to the closest point.
    index = int(np.argmin(np.abs(diff)))
    return (
        float(thresholds[index]),
        float(far[index]),
        float(frr[index]),
        float((far[index] + frr[index]) / 2),
    )


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(1, values.size + 1, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < sorted_values.size:
        end = start
        while end + 1 < sorted_values.size and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        if end > start:
            ranks[order[start : end + 1]] = (start + end + 2) / 2.0
        start = end + 1
    return ranks


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based ROC AUC (Mann-Whitney U, ties counted as half)."""
    spoof = scores[labels == 1]
    bonafide = scores[labels == 0]
    ranks = _rankdata(np.concatenate([spoof, bonafide]))
    rank_sum = float(ranks[: spoof.size].sum())
    return (rank_sum - spoof.size * (spoof.size + 1) / 2.0) / (spoof.size * bonafide.size)


def _min_dcf(
    far: np.ndarray,
    frr: np.ndarray,
    thresholds: np.ndarray,
    *,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_false_alarm: float = 10.0,
) -> tuple[float, float]:
    cost = c_miss * p_target * frr + c_false_alarm * (1.0 - p_target) * far
    normalizer = min(c_miss * p_target, c_false_alarm * (1.0 - p_target))
    index = int(np.argmin(cost))
    return float(cost[index] / normalizer), float(thresholds[index])


def eer(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_false_alarm: float = 10.0,
) -> EerResult:
    """Equal error rate and companions for one set of scores."""
    thresholds, far, frr = roc_curves(scores, labels)
    threshold, far_at, frr_at, equal_rate = _interpolate_crossing(thresholds, far, frr)
    min_dcf, dcf_threshold = _min_dcf(
        far,
        frr,
        thresholds,
        p_target=p_target,
        c_miss=c_miss,
        c_false_alarm=c_false_alarm,
    )
    values, targets = _as_arrays(scores, labels)
    return EerResult(
        eer=equal_rate,
        threshold=threshold,
        far=far_at,
        frr=frr_at,
        auc=_auc(values, targets),
        min_dcf=min_dcf,
        dcf_threshold=dcf_threshold,
        n_bonafide=int((targets == 0).sum()),
        n_spoof=int((targets == 1).sum()),
    )


def det_curve(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(far, frr)`` for plotting a DET curve."""
    _, far, frr = roc_curves(scores, labels)
    return far, frr


def cluster_bootstrap_ci(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 1337,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile CI for EER from a bootstrap over *groups* (speakers).

    Segments from one speaker are not independent, so the resampling unit is
    the group, not the segment. Groups are drawn with replacement.
    """
    values, targets = _as_arrays(scores, labels)
    keys = np.asarray(groups)
    if keys.shape != values.shape:
        raise ValueError("groups must align with scores")
    unique, inverse = np.unique(keys, return_inverse=True)
    buckets = [np.flatnonzero(inverse == index) for index in range(unique.size)]
    rng = np.random.default_rng(seed)

    estimates: list[float] = []
    for _ in range(n_boot):
        picks = rng.integers(0, unique.size, size=unique.size)
        indices = np.concatenate([buckets[pick] for pick in picks])
        fold_labels = targets[indices]
        if np.unique(fold_labels).size < 2:
            continue
        estimates.append(eer(values[indices], fold_labels).eer)

    if not estimates:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(estimates, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)
