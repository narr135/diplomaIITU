"""Normalisation, VAD and segmentation on synthetic audio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.preprocess.normalize import normalize_file
from src.preprocess.segment import segment_speech
from src.preprocess.vad import SpeechRegion, detect_speech, energy_vad


def _write_stereo(path: Path, sample_rate: int = 48000, duration_s: float = 2.0) -> None:
    t = np.arange(int(sample_rate * duration_s)) / sample_rate
    tone = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    left = np.zeros_like(tone)
    stereo = np.stack([left, tone], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sample_rate, subtype="PCM_16")


def test_normalize_selects_active_channel_and_resamples(tmp_path: Path) -> None:
    source = tmp_path / "input.wav"
    destination = tmp_path / "out" / "normalised.wav"
    _write_stereo(source)

    result = normalize_file(source, destination, target_dbfs=-20.0)

    assert destination.exists()
    assert result.active_channel == 1
    assert result.output_sample_rate == 16000
    samples, sample_rate = sf.read(str(destination), always_2d=True)
    assert sample_rate == 16000
    assert samples.shape[1] == 1
    assert np.max(np.abs(samples)) <= 0.99 + 1e-6


def test_energy_vad_finds_speech_and_gaps() -> None:
    sample_rate = 16000
    silence = np.zeros(sample_rate, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 200 * np.arange(sample_rate) / sample_rate).astype(np.float32)
    signal = np.concatenate([silence, tone, silence, tone, silence])

    regions = energy_vad(signal, sample_rate)

    assert len(regions) == 2
    assert regions[0].start_s > 0.5
    assert regions[1].end_s < 4.3


def test_detect_speech_accepts_silero_fallback() -> None:
    sample_rate = 16000
    tone = 0.2 * np.sin(2 * np.pi * 200 * np.arange(sample_rate) / sample_rate).astype(np.float32)
    regions = detect_speech(tone, sample_rate, method="silero")
    assert regions


def test_segment_speech_respects_min_ratio() -> None:
    sample_rate = 16000
    signal = np.zeros(sample_rate * 8, dtype=np.float32)
    regions = [SpeechRegion(0.0, 8.0)]

    segments = segment_speech(signal, sample_rate, regions, window_s=4.0, hop_s=2.0)

    assert [round(segment.start_s, 1) for segment in segments] == [0.0, 2.0, 4.0]
    assert all(segment.speech_ratio == 1.0 for segment in segments)

    sparse = segment_speech(
        signal, sample_rate, [SpeechRegion(0.0, 1.0)], window_s=4.0, hop_s=2.0
    )
    assert sparse == []
