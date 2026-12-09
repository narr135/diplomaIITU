"""Spoof predictor plumbing with a dummy scorer (no model file)."""

from __future__ import annotations

import numpy as np

from src.inference import OnnxSpoofPredictor, SpoofPredictor


class _FakeSession:
    def __init__(self, value: float) -> None:
        self.value = value
        self.input_shape = None

    def run(self, output_names, feed):
        self.input_shape = feed["input_values"].shape
        return [np.asarray([[self.value]], dtype=np.float32)]


class _DummyScorer:
    def __init__(self, value: float) -> None:
        self.value = value

    def score(self, features: np.ndarray) -> np.ndarray:
        return np.asarray([self.value], dtype=np.float64)


def _tone(duration_s: float = 3.0) -> np.ndarray:
    sample_rate = 16000
    t = np.arange(int(sample_rate * duration_s)) / sample_rate
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _predictor(value: float) -> SpoofPredictor:
    predictor = SpoofPredictor(
        feature="egemaps", scorer=_DummyScorer(value), threshold=0.0, scale=1.0
    )
    predictor._features = lambda chunk: np.zeros((1, 1), dtype=np.float64)  # type: ignore[method-assign]
    return predictor


def test_decision_and_probability() -> None:
    spoof = _predictor(2.0).predict_waveform(_tone())
    bonafide = _predictor(-2.0).predict_waveform(_tone())

    assert spoof["decision"] == "spoof"
    assert float(spoof["probability"]) > 0.5
    assert bonafide["decision"] == "bonafide"
    assert float(bonafide["probability"]) < 0.5
    assert spoof["n_windows"] >= 1


def test_no_speech_falls_back_to_windows() -> None:
    silence = np.zeros(16000 * 3, dtype=np.float32)
    result = _predictor(1.0).predict_waveform(silence)

    assert result["n_windows"] >= 1
    assert "quality" in result


def test_onnx_predictor_uses_session_output() -> None:
    session = _FakeSession(2.0)
    predictor = OnnxSpoofPredictor(
        session=session,
        input_name="input_values",
        threshold=0.0,
        scale=1.0,
    )

    result = predictor.predict_waveform(_tone())

    assert result["decision"] == "spoof"
    assert result["feature"] == "wavlm-onnx"
    assert result["n_windows"] >= 1
    assert session.input_shape[0] == 1
    assert session.input_shape[1] >= 1600


def test_onnx_predictor_bonafide() -> None:
    predictor = OnnxSpoofPredictor(
        session=_FakeSession(-2.0),
        input_name="input_values",
        threshold=0.0,
        scale=1.0,
    )

    result = predictor.predict_waveform(_tone())

    assert result["decision"] == "bonafide"
    assert float(result["probability"]) < 0.5


def test_calibrated_probability() -> None:
    predictor = SpoofPredictor(
        feature="egemaps",
        scorer=_DummyScorer(2.0),
        threshold=0.0,
        scale=1.0,
        calibration={"a": 1.0, "b": 0.0},
    )
    predictor._features = lambda chunk: np.zeros((1, 1), dtype=np.float64)  # type: ignore[method-assign]

    result = predictor.predict_waveform(_tone())

    assert abs(float(result["probability"]) - 0.8808) < 1e-3
