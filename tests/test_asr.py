"""ASR parsing with a fake faster-whisper model (no download)."""

from __future__ import annotations

import numpy as np

from src.asr import normalise_text, transcribe_recording


class _Word:
    def __init__(self, word: str, start: float, end: float) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.probability = 0.9


class _Segment:
    start = 0.0
    end = 1.5
    text = " Hello world"
    avg_logprob = -0.1
    words = [_Word(" Hello", 0.0, 0.5), _Word(" world", 0.6, 1.0)]


class _Info:
    language = "en"
    language_probability = 0.99
    duration = 2.0


class _Model:
    def transcribe(self, audio, **kwargs):
        assert isinstance(audio, np.ndarray)
        assert kwargs["word_timestamps"] is True
        return iter([_Segment()]), _Info()


def test_transcribe_parses_segments_and_words() -> None:
    result = transcribe_recording(_Model(), np.zeros(16000, dtype=np.float32))

    assert result["language"] == "en"
    assert result["text"] == "Hello world"
    assert result["n_words"] == 2
    assert result["words"][0]["word"] == " Hello"
    assert result["duration_s"] == 2.0


def test_normalise_text_collapses_spaces() -> None:
    assert normalise_text([" Hello  world ", " again"]) == "Hello world again"
