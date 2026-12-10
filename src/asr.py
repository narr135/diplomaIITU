"""faster-whisper wrapper with word timestamps.

Audio is passed as a numpy waveform (not a path) so PyAV is never involved:
the ROCm image's PyAV build raises ``metadata_errors`` on some containers.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

DEFAULT_MODEL = "small.en"
DEFAULT_COMPUTE_TYPE = "int8"


def _thread_count(value: int | None = None) -> int:
    if value is not None and value > 0:
        return value
    env = os.environ.get("DIPLOMA_ASR_THREADS")
    if env:
        try:
            parsed = int(env)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return max(1, (os.cpu_count() or 4) // 2)


def load_model(
    model_size: str | None = None,
    *,
    device: str = "cpu",
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    cpu_threads: int | None = None,
) -> Any:
    from faster_whisper import WhisperModel

    model_size = model_size or os.environ.get("DIPLOMA_ASR_MODEL", DEFAULT_MODEL)
    threads = _thread_count(cpu_threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    try:
        import torch

        torch_threads = int(os.environ.get("DIPLOMA_TORCH_THREADS", "0")) or threads
        torch.set_num_threads(max(1, torch_threads))
    except Exception:
        pass

    kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
    if device in {"cpu", "auto"}:
        kwargs["cpu_threads"] = threads
    return WhisperModel(model_size, **kwargs)


def normalise_text(parts: list[str]) -> str:
    return " ".join(" ".join(parts).split())


def transcribe_recording(
    model: Any,
    audio: np.ndarray,
    language: str = "en",
    beam_size: int | None = None,
) -> dict[str, object]:
    """Transcribe a mono waveform and return segments + word timestamps."""
    if beam_size is None:
        beam_size = int(os.environ.get("DIPLOMA_ASR_BEAM", "5"))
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
