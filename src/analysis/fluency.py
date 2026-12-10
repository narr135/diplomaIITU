"""Fluency features and a small classifier trained on Speechocean762.

The feature set is the intersection of what is available in the public corpus
(no word timestamps) and in the dashboard (word timestamps). It is acoustic +
speaking rate, deliberately excluding filler/repetition counts so training and
inference see the same inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LEVELS = ("low", "medium", "high")
FLUENCY_BINS = {"low": (0, 5), "medium": (6, 7), "high": (8, 10)}


def _mfcc_names() -> list[str]:
    return [f"mfcc_mean_{index:02d}" for index in range(40)] + [
        f"mfcc_std_{index:02d}" for index in range(40)
    ]


FEATURE_NAMES = [
    "wpm",
    "voiced_ratio",
    "semitone_std",
    "semitone_range",
    "energy_mean_dbfs",
    "energy_std_db",
    "silence_ratio",
    *_mfcc_names(),
]


def _value(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number if np.isfinite(number) else 0.0


def features_from_acoustic(
    acoustic: dict[str, object], wpm: float | None
) -> dict[str, float]:
    pitch = acoustic.get("pitch", {})
    energy = acoustic.get("energy", {})
    mfcc = acoustic.get("mfcc", {})
    means = list(mfcc.get("mean", [0.0] * 40))
    stds = list(mfcc.get("std", [0.0] * 40))
    features = {
        "wpm": _value(wpm),
        "voiced_ratio": _value(pitch.get("voiced_ratio")),
        "semitone_std": _value(pitch.get("semitone_std")),
        "semitone_range": _value(pitch.get("semitone_range")),
        "energy_mean_dbfs": _value(energy.get("mean_dbfs")),
        "energy_std_db": _value(energy.get("std_db")),
        "silence_ratio": _value(energy.get("silence_ratio")),
    }
    for index in range(40):
        features[f"mfcc_mean_{index:02d}"] = _value(means[index] if index < len(means) else 0.0)
        features[f"mfcc_std_{index:02d}"] = _value(stds[index] if index < len(stds) else 0.0)
    return features


def features_from_analysis(
    acoustic: dict[str, object], speech: dict[str, object], duration_s: float
) -> dict[str, float]:
    wpm = speech.get("wpm")
    if wpm is None:
        words = _value(speech.get("n_words"))
        wpm = words / max(duration_s, 1e-6) * 60.0
    return features_from_acoustic(acoustic, float(wpm))


def vector(features: dict[str, float]) -> np.ndarray:
    return np.asarray([features.get(name, 0.0) for name in FEATURE_NAMES], dtype=np.float64)


def level_from_score(score: float) -> str:
    if score >= 8:
        return "high"
    if score >= 6:
        return "medium"
    return "low"


@dataclass
class NumpyFluencyModel:
    """Scikit-learn-free fluency model loaded from a small JSON bundle."""

    feature_names: list[str]
    classes: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)

    def predict_features(self, features: dict[str, float]) -> dict[str, object]:
        row = np.asarray(
            [features.get(name, 0.0) for name in self.feature_names], dtype=np.float64
        )
        scaled = (row - self.mean) / np.maximum(self.scale, 1e-9)
        logits = scaled @ self.coef.T + self.intercept
        logits = logits - logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        best = int(np.argmax(probabilities))
        return {
            "level": self.classes[best],
            "probability": round(float(probabilities[best]), 3),
            "probabilities": {
                name: round(float(probabilities[index]), 3)
                for index, name in enumerate(self.classes)
            },
        }

    def predict_analysis(
        self, acoustic: dict[str, object], speech: dict[str, object], duration_s: float
    ) -> dict[str, object]:
        return self.predict_features(features_from_analysis(acoustic, speech, duration_s))


@dataclass
class FluencyModel:
    pipeline: object
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    classes: list[str] = field(default_factory=lambda: list(LEVELS))
    metadata: dict[str, object] = field(default_factory=dict)

    def predict_features(self, features: dict[str, float]) -> dict[str, object]:
        row = np.asarray(
            [[features.get(name, 0.0) for name in self.feature_names]], dtype=np.float64
        )
        probabilities = np.asarray(self.pipeline.predict_proba(row), dtype=np.float64)[0]
        order = np.argsort(probabilities)[::-1]
        best = int(order[0])
        return {
            "level": str(self.pipeline.classes_[best]),
            "probability": round(float(probabilities[best]), 3),
            "probabilities": {
                str(self.pipeline.classes_[index]): round(float(probabilities[index]), 3)
                for index in range(len(probabilities))
            },
        }

    def predict_analysis(
        self, acoustic: dict[str, object], speech: dict[str, object], duration_s: float
    ) -> dict[str, object]:
        return self.predict_features(features_from_analysis(acoustic, speech, duration_s))


def save_model(path: Path | str, model: FluencyModel) -> Path:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model.pipeline,
            "feature_names": model.feature_names,
            "classes": model.classes,
            "metadata": model.metadata,
        },
        path,
    )
    return path


def load_model(path: Path | str) -> FluencyModel | NumpyFluencyModel:
    path = Path(path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return NumpyFluencyModel(
            feature_names=list(payload["feature_names"]),
            classes=[str(value) for value in payload["classes"]],
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            coef=np.asarray(payload["coef"], dtype=np.float64),
            intercept=np.asarray(payload["intercept"], dtype=np.float64),
            metadata=payload.get("metadata", {}),
        )

    import joblib

    payload = joblib.load(path)
    return FluencyModel(
        pipeline=payload["pipeline"],
        feature_names=payload.get("feature_names", list(FEATURE_NAMES)),
        classes=payload.get("classes", list(LEVELS)),
        metadata=payload.get("metadata", {}),
    )


def save_numpy_model(path: Path | str, model: FluencyModel) -> Path | None:
    pipeline = model.pipeline
    scaler = pipeline.named_steps.get("standardscaler")  # type: ignore[attr-defined]
    classifier = pipeline.named_steps.get("logisticregression")  # type: ignore[attr-defined]
    if scaler is None or classifier is None:
        return None
    payload = {
        "feature_names": model.feature_names,
        "classes": [str(value) for value in classifier.classes_],
        "mean": [float(value) for value in scaler.mean_],
        "scale": [float(value) for value in scaler.scale_],
        "coef": np.asarray(classifier.coef_, dtype=float).tolist(),
        "intercept": [float(value) for value in classifier.intercept_],
        "metadata": model.metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


__all__ = [
    "FEATURE_NAMES",
    "FLUENCY_BINS",
    "LEVELS",
    "FluencyModel",
    "NumpyFluencyModel",
    "features_from_acoustic",
    "features_from_analysis",
    "level_from_score",
    "load_model",
    "save_model",
    "save_numpy_model",
    "vector",
]
