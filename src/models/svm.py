"""SVM baseline on utterance-level feature vectors (eGeMAPS)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SvmScorer:
    """StandardScaler + RBF-SVM, scored with ``decision_function``.

    ``decision_function`` is used (not ``predict_proba``) because the EER only
    needs a monotonic score; Platt scaling would add cost without improving
    ranking.
    """

    C: float = 1.0
    gamma: str = "scale"
    kernel: str = "rbf"
    class_weight: str | None = "balanced"

    def fit(self, features: np.ndarray, labels: np.ndarray) -> SvmScorer:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("feature matrix contains non-finite values")

        self.model_ = make_pipeline(
            StandardScaler(),
            SVC(
                C=self.C,
                gamma=self.gamma,
                kernel=self.kernel,
                class_weight=self.class_weight,
            ),
        )
        self.model_.fit(values, np.asarray(labels, dtype=np.int64))
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        return np.asarray(self.model_.decision_function(values), dtype=np.float64).reshape(-1)
