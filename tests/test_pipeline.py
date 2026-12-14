"""End-to-end analysis pipeline with a fake ASR model (no Whisper download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.analysis.pipeline import analyze_response


class _Word:
    def __init__(self, word: str, start: float, end: float) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.probability = 0.9


class _Segment:
    start = 0.0
    end = 2.0
    text = " Hello there"
    avg_logprob = -0.1
    words = [_Word(" Hello", 0.2, 0.7), _Word(" there", 1.0, 1.5)]


class _Info:
    language = "en"
    language_probability = 0.99
    duration = 3.0


class _Asr:
    def transcribe(self, audio, **kwargs):
        return iter([_Segment()]), _Info()


class _Fluency:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_analysis(self, acoustic, speech, duration):
        return {
            "level": "high",
            "probability": self.probability,
            "probabilities": {"high": self.probability},
        }


class _Encoder:
    def encode(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2.0)


def _tone(path: Path) -> Path:
    sample_rate = 16000
    t = np.arange(sample_rate * 3) / sample_rate
    signal = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(path), signal, sample_rate)
    return path


def test_analyze_response_produces_report(tmp_path: Path) -> None:
    audio = _tone(tmp_path / "response.wav")

    result = analyze_response(audio, _Asr())

    assert result["duration_s"] == 3.0
    assert result["asr"]["language"] == "en"
    assert result["speech"]["n_words"] == 2
    assert 0.0 <= float(result["evaluation"]["overall"]) <= 100.0
    assert result["evaluation"]["recommendations"]
    assert result["speech"]["highlighted"]
    assert result["features"]
    assert any(row["kind"] == "response" for row in result["features"])
    assert any(row["kind"] == "window" for row in result["features"])


def test_low_confidence_fluency_falls_back_to_rubric(tmp_path: Path) -> None:
    audio = _tone(tmp_path / "response.wav")

    result = analyze_response(audio, _Asr(), fluency_model=_Fluency(0.1))

    assert result["fluency_gated"] is True
    assert result["evaluation"]["fluency_gated"] is True


def test_content_is_included_when_model_answer_is_given(tmp_path: Path) -> None:
    audio = _tone(tmp_path / "response.wav")

    result = analyze_response(
        audio,
        _Asr(),
        model_answer="Hello there.",
        key_terms="hello",
        text_encoder=_Encoder(),
    )

    assert result["content"]["available"] is True
    assert result["content"]["key_terms"]["found"] == ["hello"]
    assert result["evaluation"]["scores"]["content"] is not None
    assert result["evaluation"]["content_available"] is True
