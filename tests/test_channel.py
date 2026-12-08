"""Channel simulation: noise extraction, AAC round-trip, deterministic mixing."""

from __future__ import annotations

import numpy as np

from src.preprocess.channel import (
    aac_roundtrip,
    add_noise,
    channel_match,
    extract_noise_chunks,
)
from src.preprocess.vad import SpeechRegion

SR = 16000


def _speech_like(duration_s: float = 2.0) -> np.ndarray:
    t = np.arange(int(SR * duration_s)) / SR
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_extract_noise_chunks_returns_quiet_gaps() -> None:
    silence = np.zeros(SR, dtype=np.float32)
    tone = _speech_like(2.0)
    signal = np.concatenate([silence, tone, np.zeros(4 * SR, dtype=np.float32)])

    chunks = extract_noise_chunks(
        signal,
        SR,
        [SpeechRegion(1.0, 3.0)],
        window_s=1.0,
        max_chunks=2,
    )

    assert 1 <= len(chunks) <= 2
    assert all(chunk.shape == (SR,) for chunk in chunks)
    assert all(np.max(np.abs(chunk)) < 1e-6 for chunk in chunks)


def test_add_noise_keeps_length_and_changes_signal() -> None:
    signal = _speech_like()
    noise = np.random.default_rng(0).normal(0, 1e-4, signal.size).astype(np.float32)

    output = add_noise(signal, SR, noise, snr_db=20.0, rng=np.random.default_rng(1))

    assert output.shape == signal.shape
    assert np.isfinite(output).all()
    assert not np.allclose(output, signal)


def test_aac_roundtrip_preserves_duration() -> None:
    signal = _speech_like(1.0)

    output = aac_roundtrip(signal, SR, bitrate=96_000)

    assert abs(output.size - signal.size) < 0.05 * SR
    assert np.isfinite(output).all()
    assert np.max(np.abs(output)) > 0


def test_channel_match_is_seeded() -> None:
    signal = _speech_like(1.0)
    noise = np.random.default_rng(2).normal(0, 1e-4, (2, SR)).astype(np.float32)

    first = channel_match(
        signal, SR, noise_bank=noise, rng=np.random.default_rng(7), snr_db=25.0, bitrate=96_000
    )
    second = channel_match(
        signal, SR, noise_bank=noise, rng=np.random.default_rng(7), snr_db=25.0, bitrate=96_000
    )

    assert first.shape == second.shape
    assert np.allclose(first, second)
