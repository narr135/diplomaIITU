"""Fixed-window segmentation over detected speech regions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.audio import rms_dbfs
from src.preprocess.vad import SpeechRegion, overlap_s

DEFAULT_WINDOW_S = 4.0
DEFAULT_HOP_S = 2.0
DEFAULT_MIN_SPEECH_RATIO = 0.6


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    speech_ratio: float
    rms_dbfs: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def segment_speech(
    samples: np.ndarray,
    sample_rate: int,
    regions: list[SpeechRegion],
    *,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    min_speech_ratio: float = DEFAULT_MIN_SPEECH_RATIO,
) -> list[Segment]:
    values = np.asarray(samples, dtype=np.float32)
    duration_s = values.size / sample_rate
    if duration_s <= 0 or not regions:
        return []

    if duration_s <= window_s:
        ratio = overlap_s(regions, 0.0, duration_s) / duration_s
        if ratio >= min_speech_ratio:
            return [Segment(0.0, duration_s, ratio, rms_dbfs(values))]
        return []

    segments: list[Segment] = []
    starts = np.arange(0.0, duration_s - window_s + 1e-9, hop_s)
    for start_s in starts:
        end_s = start_s + window_s
        ratio = overlap_s(regions, float(start_s), float(end_s)) / window_s
        if ratio < min_speech_ratio:
            continue
        low = int(round(start_s * sample_rate))
        high = int(round(end_s * sample_rate))
        segments.append(
            Segment(
                start_s=float(start_s),
                end_s=float(end_s),
                speech_ratio=float(ratio),
                rms_dbfs=rms_dbfs(values[low:high]),
            )
        )
    return segments
