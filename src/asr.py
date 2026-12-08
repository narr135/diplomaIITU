"""faster-whisper wrapper with word timestamps.

Audio is passed as a numpy waveform (not a path) so PyAV is never involved:
the ROCm image's PyAV build raises ``metadata_errors`` on some containers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_MODEL = "small.en"
DEFAULT_COMPUTE_TYPE = "int8"


def load_model(
    model_size: str = DEFAULT_MODEL,
    *,
    device: str = "cpu",
    compute_type: str = DEFAULT_COMPUTE_TYPE,
) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def normalise_text(parts: list[str]) -> str:
    return " ".join(" ".join(parts).split())


def transcribe_recording(
    model: Any,
    audio: np.ndarray,
    language: str = "en",
    beam_size: int = 5,
) -> dict[str, object]:
    """Transcribe a mono waveform and return segments + word timestamps."""
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )

    out_segments: list[dict[str, object]] = []
    words: list[dict[str, object]] = []
    for segment in segments:
        out_segments.append(
            {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": segment.text.strip(),
                "avg_logprob": round(float(segment.avg_logprob), 4),
            }
        )
        for word in segment.words or []:
            words.append(
                {
                    "word": word.word,
                    "start": round(float(word.start), 3),
                    "end": round(float(word.end), 3),
                    "probability": round(float(word.probability), 4),
                }
            )

    return {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_s": round(float(info.duration), 3),
        "text": normalise_text([str(item["text"]) for item in out_segments]),
        "segments": out_segments,
        "words": words,
        "n_words": len(words),
    }


__all__ = [
    "DEFAULT_COMPUTE_TYPE",
    "DEFAULT_MODEL",
    "load_model",
    "normalise_text",
    "transcribe_recording",
]
