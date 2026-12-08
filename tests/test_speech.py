"""Speech metrics from fixed word timestamps."""

from __future__ import annotations

from src.analysis.speech import analyze_speech, highlight_transcript


def _word(text: str, start: float, end: float) -> dict[str, object]:
    return {"word": text, "start": start, "end": end}


def test_pauses_fillers_and_repetitions() -> None:
    words = [
        _word("Um,", 0.5, 0.8),
        _word("I", 1.0, 1.2),
        _word("think", 1.2, 1.5),
        _word("think", 1.6, 1.9),
        _word("you", 2.0, 2.2),
        _word("know", 2.2, 2.4),
        _word("the", 3.2, 3.4),
        _word("answer", 3.4, 3.8),
    ]

    result = analyze_speech(words, audio_duration_s=5.0)

    assert result["n_words"] == 8
    assert result["pauses"]["count"] == 1
    assert result["pauses"]["total_s"] == 0.8
    assert result["pauses"]["ratio"] == round(0.8 / 3.3, 4)
    assert result["pauses"]["leading_s"] == 0.5
    assert result["pauses"]["trailing_s"] == 1.2
    assert result["fillers"]["count"] == 2  # "um" + "you know"
    assert result["repetitions"]["count"] == 1  # "think think"
    assert "[um]" in highlight_transcript(result)


def test_highlight_marks_filler_tokens() -> None:
    words = [_word("um", 0.0, 0.2), _word("hello", 0.3, 0.7)]
    result = analyze_speech(words, audio_duration_s=1.0)

    assert highlight_transcript(result) == "[um] hello"


def test_empty_transcript_is_safe() -> None:
    result = analyze_speech([], audio_duration_s=4.0)

    assert result["n_words"] == 0
    assert result["wpm"] is None
    assert result["pauses"]["count"] == 0
