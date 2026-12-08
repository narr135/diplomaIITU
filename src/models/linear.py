"""Linear head for frozen embeddings (WavLM).

StandardScaler + L2 logistic regression, scored with ``decision_function``.
The linear form is deliberate: it exports to ONNX cleanly alongside the frozen
encoder and keeps CPU inference cheap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearScorer:
    C: float = 1.0
    max_iter: int = 2000
    class_weight: str | None = "balanced"
    solver: str = "lbfgs"

    def fit(self, features: np.ndarray, labels: np.ndarray) -> LinearScorer:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("feature matrix contains non-finite values")

        self.model_ = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
                solver=self.solver,
            ),
        )
        self.model_.fit(values, np.asarray(labels, dtype=np.int64))
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        return np.asarray(self.model_.decision_function(values), dtype=np.float64).reshape(-1)
