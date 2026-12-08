"""Waveform normalisation: active channel, 16 kHz mono, high-pass, loudness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.audio import channel_rms_dbfs, pick_active_channel, read_audio, rms_dbfs

DEFAULT_TARGET_SR = 16000
DEFAULT_TARGET_DBFS = -23.0
DEFAULT_HIGHPASS_HZ = 60.0


@dataclass(frozen=True)
class NormalizeResult:
    path: Path
    source_path: Path
    input_sample_rate: int
    output_sample_rate: int
    active_channel: int
    channels: int
    duration_s: float
    gain_db: float
    peak: float
    rms_dbfs: float


def choose_channel(samples: np.ndarray, channel: int | None = None) -> tuple[np.ndarray, int]:
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim == 1:
        return values, 0
    if channel is None:
        channel = pick_active_channel(values)
    if not 0 <= channel < values.shape[1]:
        raise ValueError(f"channel {channel} out of range for {values.shape[1]} channels")
    return values[:, channel], channel


def resample_audio(samples: np.ndarray, sample_rate: int, target_sr: int) -> np.ndarray:
    if sample_rate == target_sr:
        return samples.astype(np.float32, copy=False)
    import soxr

    return np.asarray(soxr.resample(samples, sample_rate, target_sr, quality="HQ"), dtype=np.float32)


def highpass(samples: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    if cutoff_hz <= 0:
        return samples
    from scipy.signal import butter, sosfilt

    sos = butter(4, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    return np.asarray(sosfilt(sos, samples), dtype=np.float32)


def rms_normalize(
    samples: np.ndarray,
    sample_rate: int,
    target_dbfs: float = DEFAULT_TARGET_DBFS,
    peak_ceiling: float = 0.99,
    frame_s: float = 0.02,
    active_floor_dbfs: float = -50.0,
) -> tuple[np.ndarray, float]:
    """Scale speech-active frames to ``target_dbfs`` and cap the peak.

    This is an RMS-based approximation, not EBU R128; it is deterministic and
    enough for cross-recording level matching.
    """
    values = np.asarray(samples, dtype=np.float32)
    frame = max(1, int(round(sample_rate * frame_s)))
    count = values.size // frame
    if count == 0:
        return values, 0.0

    frames = values[: count * frame].reshape(count, frame).astype(np.float64)
    energies = np.mean(np.square(frames), axis=1)
    db = 10.0 * np.log10(np.maximum(energies, 1e-24))
    floor = max(active_floor_dbfs, float(np.percentile(db, 10)) + 10.0)
    active = energies[db > floor]
    level_db = 10.0 * np.log10(max(float(active.mean()) if active.size else float(energies.mean()), 1e-24))

    gain = 10.0 ** ((target_dbfs - level_db) / 20.0)
    peak = float(np.max(np.abs(values))) * gain
    if peak > peak_ceiling:
        gain *= peak_ceiling / peak

    output = (values * gain).astype(np.float32)
    level_after = rms_dbfs(output)
    return output, target_dbfs - level_after


def normalize_file(
    source: Path,
    destination: Path,
    *,
    target_sr: int = DEFAULT_TARGET_SR,
    channel: int | None = None,
    highpass_hz: float = DEFAULT_HIGHPASS_HZ,
    target_dbfs: float = DEFAULT_TARGET_DBFS,
) -> NormalizeResult:
    samples, input_sr = read_audio(source)
    mono, active_channel = choose_channel(samples, channel)
    mono = resample_audio(mono, input_sr, target_sr)
    mono = highpass(mono, target_sr, highpass_hz)
    mono, gain_db = rms_normalize(mono, target_sr, target_dbfs=target_dbfs)

    destination.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    sf.write(str(destination), mono, target_sr, subtype="PCM_16", format="WAV")

    return NormalizeResult(
        path=destination,
        source_path=source,
        input_sample_rate=input_sr,
        output_sample_rate=target_sr,
        active_channel=active_channel,
        channels=int(samples.shape[1]) if samples.ndim == 2 else 1,
        duration_s=float(mono.size / target_sr),
        gain_db=float(gain_db),
        peak=float(np.max(np.abs(mono))),
        rms_dbfs=rms_dbfs(mono),
    )


__all__ = [
    "DEFAULT_HIGHPASS_HZ",
    "DEFAULT_TARGET_DBFS",
    "DEFAULT_TARGET_SR",
    "NormalizeResult",
    "channel_rms_dbfs",
    "choose_channel",
    "highpass",
    "normalize_file",
    "resample_audio",
    "rms_normalize",
]
