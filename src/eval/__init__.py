"""Evaluation: metrics, splits, reporting and the evaluation CLI."""

from src.eval.metrics import EerResult, cluster_bootstrap_ci, det_curve, eer
from src.eval.protocol import Fold, assert_no_group_leakage, load_manifest

__all__ = [
    "EerResult",
    "Fold",
    "assert_no_group_leakage",
    "cluster_bootstrap_ci",
    "det_curve",
    "eer",
    "load_manifest",
]
