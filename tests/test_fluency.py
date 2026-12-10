"""Fluency feature vector, model prediction and JSON backend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.analysis.fluency import (
    FEATURE_NAMES,
    FluencyModel,
    features_from_acoustic,
    level_from_score,
    load_model,
    vector,
)


def _acoustic() -> dict[str, object]:
    return {
        "pitch": {"voiced_ratio": 0.55, "semitone_std": 2.4, "semitone_range": 5.1},
        "energy": {"mean_dbfs": -23.0, "std_db": 3.2, "silence_ratio": 0.18},
        "mfcc": {"mean": [0.5] * 40, "std": [0.1] * 40},
    }


def test_feature_vector_matches_names() -> None:
    features = features_from_acoustic(_acoustic(), wpm=92.0)

    values = vector(features)

    assert values.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(values).all()
    assert features["wpm"] == 92.0


def test_level_bins() -> None:
    assert level_from_score(3) == "low"
    assert level_from_score(5) == "low"
    assert level_from_score(6) == "medium"
    assert level_from_score(9) == "high"


class _DummyPipeline:
    classes_ = np.asarray(["high", "low", "medium"])

    def predict_proba(self, row):
        return np.asarray([[0.7, 0.1, 0.2]])


def test_model_prediction_uses_class_order() -> None:
    model = FluencyModel(pipeline=_DummyPipeline())

    result = model.predict_features({name: 0.0 for name in FEATURE_NAMES})

    assert result["level"] == "high"
    assert result["probability"] == 0.7
    assert result["probabilities"]["low"] == 0.1


def test_numpy_json_backend(tmp_path: Path) -> None:
    payload = {
        "feature_names": ["a", "b"],
        "classes": ["low", "high"],
        "mean": [0.0, 0.0],
        "scale": [1.0, 1.0],
        "coef": [[1.0, 0.0], [0.0, 1.0]],
        "intercept": [0.0, 0.0],
        "metadata": {},
    }
    path = tmp_path / "fluency.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    model = load_model(path)
    result = model.predict_features({"a": 0.0, "b": 10.0})

    assert result["level"] == "high"
    assert result["probability"] > 0.99
