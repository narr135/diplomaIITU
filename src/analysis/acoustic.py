"""Acoustic analysis: pitch, energy, MFCCs and vocal stability.

Everything is computed from a mono 16 kHz waveform. Parselmouth (Praat) is used
for F0 and for jitter/shimmer/HNR, librosa for MFCCs, and a simple frame-energy
pass for loudness. Jitter/shimmer are only meaningful on a sustained phonation;
the dashboard calls ``voice_stability`` on its dedicated vowel recording.
"""

from __future__ import annotations

import numpy as np

from src.preprocess.vad import frame_energy_db

DEFAULT_PITCH_FLOOR = 75.0
DEFAULT_PITCH_CEILING = 500.0
DEFAULT_N_MFCC = 40
DEFAULT_N_FFT = 512
DEFAULT_HOP = 160
DEFAULT_N_MELS = 40
MAX_CONTOUR_POINTS = 1200
MAX_MFCC_FRAMES = 240


def _mel(frequency: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(frequency) / 700.0)


def _mel_inverse(value: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(value) / 2595.0) - 1.0)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int = DEFAULT_N_FFT,
    n_mels: int = DEFAULT_N_MELS,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    fmax = fmax or sample_rate / 2.0
    mels = np.linspace(float(_mel(fmin)), float(_mel(fmax)), n_mels + 2)
    frequencies = np.asarray(_mel_inverse(mels), dtype=np.float64)
    bins = np.floor((n_fft + 1) * frequencies / sample_rate).astype(int)
    bins = np.maximum.accumulate(bins)
    for index in range(1, bins.size):
        if bins[index] <= bins[index - 1]:
            bins[index] = bins[index - 1] + 1
    bins = np.minimum(bins, n_fft // 2)

    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for index in range(n_mels):
        left, center, right = bins[index], bins[index + 1], bins[index + 2]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for frequency in range(left, min(center, bank.shape[1])):
            bank[index, frequency] = (frequency - left) / (center - left)
        for frequency in range(center, min(right, bank.shape[1])):
            bank[index, frequency] = (right - frequency) / (right - center)
    return bank


def _sound(samples: np.ndarray, sample_rate: int):
    import parselmouth

    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    return parselmouth.Sound(values, sampling_frequency=sample_rate)


def _resample_contour(values: np.ndarray, limit: int = MAX_CONTOUR_POINTS) -> np.ndarray:
    if values.size <= limit:
        return values
    index = np.linspace(0, values.size - 1, limit).astype(int)
    return values[index]


def pitch_analysis(
    samples: np.ndarray,
    sample_rate: int,
    *,
    floor: float = DEFAULT_PITCH_FLOOR,
    ceiling: float = DEFAULT_PITCH_CEILING,
) -> dict[str, object]:
    sound = _sound(samples, sample_rate)
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    frequency = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    strength = np.asarray(pitch.selected_array["strength"], dtype=np.float64)
    times = np.asarray(pitch.xs(), dtype=np.float64)
    voiced = frequency > 0.0

    result: dict[str, object] = {
        "voiced_ratio": round(float(voiced.mean()), 4) if voiced.size else 0.0,
        "median_hz": None,
        "mean_hz": None,
        "std_hz": None,
        "min_hz": None,
        "max_hz": None,
        "semitone_std": None,
        "semitone_range": None,
        "mean_strength": round(float(strength[voiced].mean()), 4) if voiced.any() else 0.0,
        "contour": {
            "times": [round(float(value), 3) for value in _resample_contour(times)],
            "hz": [round(float(value), 2) if value > 0 else None for value in _resample_contour(frequency)],
        },
    }

    if voiced.sum() >= 5:
        hz = frequency[voiced]
        median = float(np.median(hz))
        semitones = 12.0 * np.log2(hz / median)
        result.update(
            {
                "median_hz": round(median, 2),
                "mean_hz": round(float(hz.mean()), 2),
                "std_hz": round(float(hz.std()), 2),
                "min_hz": round(float(hz.min()), 2),
                "max_hz": round(float(hz.max()), 2),
                "semitone_std": round(float(semitones.std()), 3),
                "semitone_range": round(
                    float(np.percentile(semitones, 95) - np.percentile(semitones, 5)), 3
                ),
            }
        )
    return result


def energy_analysis(samples: np.ndarray, sample_rate: int) -> dict[str, object]:
    db = frame_energy_db(samples, sample_rate)
    if db.size == 0:
        return {"mean_dbfs": None, "std_db": None, "p10_db": None, "p90_db": None,
                "silence_ratio": 0.0, "contour": {"times": [], "db": []}}

    floor = float(np.percentile(db, 10))
    active = db > max(floor + 10.0, -50.0)
    times = np.arange(db.size, dtype=np.float64) * 0.01
    return {
        "mean_dbfs": round(float(db[active].mean()), 2) if active.any() else round(float(db.mean()), 2),
        "std_db": round(float(db[active].std()), 2) if active.any() else 0.0,
        "p10_db": round(float(np.percentile(db, 10)), 2),
        "p90_db": round(float(np.percentile(db, 90)), 2),
        "silence_ratio": round(float((~active).mean()), 4),
        "contour": {
            "times": [round(float(value), 3) for value in _resample_contour(times)],
            "db": [round(float(value), 2) for value in _resample_contour(db)],
        },
    }


def mfcc_analysis(
    samples: np.ndarray, sample_rate: int, *, include_matrix: bool = True
) -> dict[str, object]:
    from scipy.fft import dct

    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    frame = DEFAULT_N_FFT
    hop = DEFAULT_HOP
    if values.size < frame:
        values = np.pad(values, (0, frame - values.size))
    count = 1 + (values.size - frame) // hop
    strides = (values.strides[0] * hop, values.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        values, shape=(count, frame), strides=strides
    )
    windowed = frames * np.hamming(frame)
    spectrum = np.abs(np.fft.rfft(windowed, n=DEFAULT_N_FFT, axis=1)) ** 2
    energies = spectrum @ _mel_filterbank(
        sample_rate, DEFAULT_N_FFT, DEFAULT_N_MELS, fmin=20.0
    ).T
    log_energies = np.log(np.maximum(energies, 1e-10))
    cepstra = dct(log_energies, type=2, norm="ortho", axis=1)[:, :DEFAULT_N_MFCC]
    matrix = cepstra.T
    if matrix.shape[1] > MAX_MFCC_FRAMES:
        index = np.linspace(0, matrix.shape[1] - 1, MAX_MFCC_FRAMES).astype(int)
        matrix = matrix[:, index]
    result: dict[str, object] = {
        "mean": [round(float(value), 3) for value in cepstra.mean(axis=0)],
        "std": [round(float(value), 3) for value in cepstra.std(axis=0)],
        "n_frames": int(count),
    }
    if include_matrix:
        result["matrix"] = [[round(float(value), 3) for value in row] for row in matrix.tolist()]
    return result


def voice_stability(samples: np.ndarray, sample_rate: int) -> dict[str, object]:
    """Jitter, shimmer and HNR. Valid for a sustained vowel, not running speech."""
    import parselmouth

    sound = _sound(samples, sample_rate)
    if sound.get_total_duration() < 0.3:
        return {"jitter_pct": None, "shimmer_pct": None, "hnr_db": None, "valid": False}

    try:
        point_process = parselmouth.praat.call(
            sound, "To PointProcess (periodic, cc)", DEFAULT_PITCH_FLOOR, DEFAULT_PITCH_CEILING
        )
        jitter = float(
            parselmouth.praat.call(
                point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3
            )
        )
        shimmer = float(
            parselmouth.praat.call(
                [sound, point_process], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6
            )
        )
    except Exception:
        jitter, shimmer = float("nan"), float("nan")

    try:
        harmonicity = sound.to_harmonicity_cc(
            time_step=0.01,
            minimum_pitch=DEFAULT_PITCH_FLOOR,
            silence_threshold=0.1,
            periods_per_window=1.0,
        )
        values = np.asarray(harmonicity.values, dtype=np.float64)
        values = values[np.isfinite(values) & (values > -200.0)]
        hnr = float(values.mean()) if values.size else float("nan")
    except Exception:
        hnr = float("nan")

    def clean(value: float, scale: float = 1.0) -> float | None:
        if not np.isfinite(value):
            return None
        return round(float(value) * scale, 3)

    return {
        "jitter_pct": clean(jitter, 100.0),
        "shimmer_pct": clean(shimmer, 100.0),
        "hnr_db": clean(hnr),
        "valid": bool(np.isfinite(jitter) and np.isfinite(shimmer)),
    }


def input_quality(samples: np.ndarray, sample_rate: int) -> dict[str, object]:
    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    db = frame_energy_db(values, sample_rate)
    noise = float(np.percentile(db, 10)) if db.size else -80.0
    speech = float(np.percentile(db, 90)) if db.size else -80.0
    snr = speech - noise
    clipping = float(np.mean(np.abs(values) >= 0.999)) if values.size else 0.0
    duration = values.size / sample_rate

    reasons: list[str] = []
    if snr < 12.0:
        reasons.append("low signal-to-noise ratio")
    if clipping > 0.01:
        reasons.append("clipping")
    if duration < 5.0:
        reasons.append("short recording")
    return {
        "snr_db": round(snr, 2),
        "clipping_ratio": round(clipping, 4),
        "dc_offset": round(float(np.abs(values.mean())) if values.size else 0.0, 4),
        "duration_s": round(duration, 2),
        "ok": not reasons,
        "reasons": reasons,
    }


def analyze_acoustic(samples: np.ndarray, sample_rate: int) -> dict[str, object]:
    return {
        "pitch": pitch_analysis(samples, sample_rate),
        "energy": energy_analysis(samples, sample_rate),
        "mfcc": mfcc_analysis(samples, sample_rate),
        "quality": input_quality(samples, sample_rate),
    }


__all__ = [
    "analyze_acoustic",
    "energy_analysis",
    "input_quality",
    "mfcc_analysis",
    "pitch_analysis",
    "voice_stability",
]
