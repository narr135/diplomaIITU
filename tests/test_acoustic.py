"""Acoustic feature extraction on synthetic audio."""

from __future__ import annotations

import numpy as np

from src.analysis.acoustic import (
    analyze_acoustic,
    energy_analysis,
    input_quality,
    mfcc_analysis,
    pitch_analysis,
    voice_stability,
)

SR = 16000


def _tone(frequency: float = 220.0, duration_s: float = 2.0) -> np.ndarray:
    t = np.arange(int(SR * duration_s)) / SR
    return (0.2 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def test_pitch_estimates_tone_frequency() -> None:
    result = pitch_analysis(_tone(), SR)

    assert result["median_hz"] == 220.0 or abs(float(result["median_hz"]) - 220.0) < 2.0
    assert result["voiced_ratio"] > 0.8
    assert len(result["contour"]["times"]) == len(result["contour"]["hz"])


def test_energy_and_quality_are_finite() -> None:
    signal = _tone()

    energy = energy_analysis(signal, SR)
    quality = input_quality(signal, SR)

    assert np.isfinite(energy["mean_dbfs"])
    assert quality["duration_s"] == 2.0
    assert "short recording" in quality["reasons"]
    assert quality["ok"] is False


def test_mfcc_shape() -> None:
    result = mfcc_analysis(_tone(), SR)

    assert len(result["mean"]) == 40
    assert len(result["matrix"]) == 40
    assert result["n_frames"] > 0
    assert np.isfinite(np.asarray(result["matrix"], dtype=float)).all()


def test_voice_stability_returns_valid_metrics_or_none() -> None:
    result = voice_stability(_tone(duration_s=2.0), SR)

    assert set(result) == {"jitter_pct", "shimmer_pct", "hnr_db", "valid"}
    if result["valid"]:
        assert np.isfinite(float(result["jitter_pct"]))
        assert np.isfinite(float(result["shimmer_pct"]))


def test_analyze_acoustic_keys() -> None:
    result = analyze_acoustic(_tone(), SR)

    assert set(result) == {"pitch", "energy", "mfcc", "quality"}
