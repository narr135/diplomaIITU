"""Energy-based voice activity detection (no external model required).

Silero VAD is used automatically when ``silero-vad`` happens to be installed;
otherwise the deterministic energy VAD below is used. That keeps the pipeline
fully offline and dependency-stable.

Frame resolution is 10 ms (20 ms windows, 10 ms hop).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_MS = 20
HOP_MS = 10


@dataclass(frozen=True)
class SpeechRegion:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def frame_energy_db(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: int = FRAME_MS,
    hop_ms: int = HOP_MS,
) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float64)
    frame = max(1, int(round(sample_rate * frame_ms / 1000)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000)))
    if values.size < frame:
        return np.array([10.0 * np.log10(max(float(np.mean(np.square(values))) if values.size else 1e-24, 1e-24))])

    count = 1 + (values.size - frame) // hop
    strides = (values.strides[0] * hop, values.strides[0])
    frames = np.lib.stride_tricks.as_strided(values, shape=(count, frame), strides=strides)
    energies = np.mean(np.square(frames), axis=1)
    return 10.0 * np.log10(np.maximum(energies, 1e-24))


def mask_to_regions(mask: np.ndarray, hop_s: float, frame_s: float) -> list[SpeechRegion]:
    regions: list[SpeechRegion] = []
    start: int | None = None
    for index, active in enumerate(mask):
        if active and start is None:
            start = index
        elif not active and start is not None:
            regions.append(SpeechRegion(start * hop_s, index * hop_s + frame_s))
            start = None
    if start is not None:
        regions.append(SpeechRegion(start * hop_s, len(mask) * hop_s + frame_s))
    return regions


def merge_regions(
    regions: list[SpeechRegion],
    min_gap_s: float = 0.25,
    min_speech_s: float = 0.20,
) -> list[SpeechRegion]:
    if not regions:
        return []
    merged: list[SpeechRegion] = [regions[0]]
    for region in regions[1:]:
        previous = merged[-1]
        if region.start_s - previous.end_s <= min_gap_s:
            merged[-1] = SpeechRegion(previous.start_s, max(previous.end_s, region.end_s))
        else:
            merged.append(region)
    return [region for region in merged if region.duration_s >= min_speech_s]


def energy_vad(
    samples: np.ndarray,
    sample_rate: int,
    threshold_db: float = -45.0,
    min_gap_s: float = 0.25,
    min_speech_s: float = 0.20,
) -> list[SpeechRegion]:
    db = frame_energy_db(samples, sample_rate)
    if db.size == 0:
        return []
    floor = float(np.percentile(db, 10))
    median = float(np.percentile(db, 50))
    # Adaptive threshold, but never so high that a file without silence (or a
    # constant-level signal) is classified as entirely non-speech.
    threshold = max(threshold_db, min(floor + 10.0, median - 5.0))
    mask = db > threshold
    hop_s = HOP_MS / 1000.0
    frame_s = FRAME_MS / 1000.0
    return merge_regions(mask_to_regions(mask, hop_s, frame_s), min_gap_s, min_speech_s)


def silero_vad(
    samples: np.ndarray,
    sample_rate: int,
    min_gap_s: float = 0.25,
    min_speech_s: float = 0.20,
) -> list[SpeechRegion] | None:
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        return None
    if sample_rate != 16000:
        return None
    model = load_silero_vad()
    import torch

    timestamps = get_speech_timestamps(
        torch.from_numpy(np.asarray(samples, dtype=np.float32)),
        model,
        sampling_rate=sample_rate,
        min_silence_duration_ms=int(min_gap_s * 1000),
        min_speech_duration_ms=int(min_speech_s * 1000),
    )
    regions = [
        SpeechRegion(item["start"] / sample_rate, item["end"] / sample_rate)
        for item in timestamps
    ]
    return merge_regions(regions, min_gap_s, min_speech_s)


def detect_speech(
    samples: np.ndarray,
    sample_rate: int,
    method: str = "energy",
    threshold_db: float = -45.0,
    min_gap_s: float = 0.25,
    min_speech_s: float = 0.20,
) -> list[SpeechRegion]:
    if method == "silero":
        regions = silero_vad(
            samples, sample_rate, min_gap_s=min_gap_s, min_speech_s=min_speech_s
        )
        if regions is not None:
            return regions
    return energy_vad(
        samples,
        sample_rate,
        threshold_db=threshold_db,
        min_gap_s=min_gap_s,
        min_speech_s=min_speech_s,
    )


def overlap_s(regions: list[SpeechRegion], start_s: float, end_s: float) -> float:
    total = 0.0
    for region in regions:
        low = max(start_s, region.start_s)
        high = min(end_s, region.end_s)
        if high > low:
            total += high - low
    return total
