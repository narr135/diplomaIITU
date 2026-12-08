"""Train/test protocols and leakage checks.

Two protocols are supported:

``speaker_cv``
    Use the pre-assigned speaker-disjoint ``fold`` column (seed 1337). A fold
    ``f`` is held out, the other folds train and validate.

``logo``
    Leave-one-generator-out: train on every generator except ``g`` and test on
    ``g``. Requires a ``generator`` column (``human``, ``piper``, ``xtts_v2``).

The leakage rule is always the same: a ``group_id`` (source speaker, or a
synthetic voice) must not appear in both the train and test side of a split.
For cloned speech the clone inherits the source speaker's ``group_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"segment_id", "label", "speaker_id", "fold"}


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray
    test: np.ndarray

    @property
    def n_train(self) -> int:
        return int(self.train.size)

    @property
    def n_test(self) -> int:
        return int(self.test.size)


def load_manifest(path: Path | str) -> pd.DataFrame:
    """Load a segment manifest and apply the project-wide filtering rules."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    if "group_id" not in frame.columns:
        frame["group_id"] = frame["speaker_id"]
    if "generator" not in frame.columns:
        frame["generator"] = "human"
    if "recording_id" not in frame.columns:
        frame["recording_id"] = frame["segment_id"]

    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str) != "exclude"]

    frame = frame.copy()
    frame["label"] = frame["label"].astype(int)
    frame["fold"] = frame["fold"].astype(int)
    frame = frame[frame["fold"] >= 0]
    return frame.reset_index(drop=True)


def speaker_cv_folds(frame: pd.DataFrame, fold_column: str = "fold") -> list[Fold]:
    folds: list[Fold] = []
    for value in sorted(frame[fold_column].unique()):
        test = np.flatnonzero(frame[fold_column].to_numpy() == value)
        train = np.flatnonzero(frame[fold_column].to_numpy() != value)
        folds.append(Fold(name=f"fold_{int(value)}", train=train, test=test))
    return folds


def leave_one_generator_folds(
    frame: pd.DataFrame,
    fold_column: str = "fold",
    generator_column: str = "generator",
) -> list[Fold]:
    """Leave-one-generator-out, crossed with speaker-disjoint folds.

    For held-out generator ``g`` and speaker fold ``f``::

        train = fold != f and generator != g
        test  = fold == f and (generator == g or generator == "human")

    Bonafide speech is always present in both sides; only the attack generator
    is held out. Speakers never straddle the boundary because ``f`` does.
    """
    generators = frame[generator_column].astype(str).to_numpy()
    fold_values = frame[fold_column].to_numpy()
    labels = frame["label"].to_numpy()
    attacks = sorted(set(generators) - {"human"})

    folds: list[Fold] = []
    for generator in attacks:
        for value in sorted(set(fold_values.tolist())):
            test_mask = (fold_values == value) & (
                (generators == generator) | (generators == "human")
            )
            train_mask = (fold_values != value) & (generators != generator)
            test = np.flatnonzero(test_mask)
            train = np.flatnonzero(train_mask)
            if train.size == 0 or test.size == 0:
                continue
            if np.unique(labels[train]).size < 2 or np.unique(labels[test]).size < 2:
                continue
            folds.append(
                Fold(name=f"logo_{generator}_fold_{int(value)}", train=train, test=test)
            )
    return folds


def build_folds(frame: pd.DataFrame, protocol: str) -> list[Fold]:
    if protocol == "speaker_cv":
        return speaker_cv_folds(frame)
    if protocol == "logo":
        return leave_one_generator_folds(frame)
    raise ValueError(f"unknown protocol: {protocol}")


def assert_no_group_leakage(
    frame: pd.DataFrame, folds: list[Fold], group_column: str = "group_id"
) -> None:
    """Raise if any group straddles the train/test boundary or a side is empty."""
    groups = frame[group_column].astype(str).to_numpy()
    labels = frame["label"].to_numpy()
    for fold in folds:
        overlap = set(groups[fold.train]) & set(groups[fold.test])
        if overlap:
            listed = ", ".join(sorted(overlap)[:5])
            raise ValueError(f"{fold.name}: {len(overlap)} group(s) leak across split: {listed}")
        if fold.train.size == 0 or fold.test.size == 0:
            raise ValueError(f"{fold.name}: empty train or test split")
        if np.unique(labels[fold.train]).size < 2:
            raise ValueError(f"{fold.name}: training side has a single class")
