"""Rubric scoring behaviour."""

from __future__ import annotations

from src.analysis.rubric import evaluate, load_rubric, score_fluency, score_pace


def _speech(wpm: float = 80.0, pause_ratio: float = 0.2, fillers: float = 2.0, repetitions: float = 0.5):
    return {
        "wpm": wpm,
        "pauses": {"count": 5, "total_s": 10.0, "mean_s": 2.0, "max_s": 4.0,
                    "ratio": pause_ratio, "leading_s": 0.0, "trailing_s": 0.0, "events": []},
        "fillers": {"count": 2, "per_minute": fillers, "counts": {"um": 2}, "events": []},
        "repetitions": {"count": 1, "per_minute": repetitions, "events": []},
    }


def _acoustic():
    return {
        "pitch": {"semitone_std": 3.0, "voiced_ratio": 0.6},
        "energy": {"std_db": 3.0},
        "quality": {"clipping_ratio": 0.0, "reasons": [], "ok": True},
        "mfcc": {"mean": [0.0] * 40, "std": [0.0] * 40, "matrix": [], "n_frames": 0},
    }


def test_scores_are_bounded_and_weighted() -> None:
    result = evaluate(_acoustic(), _speech())

    for value in result["scores"].values():
        assert value is None or 0.0 <= float(value) <= 100.0
    assert 0.0 <= result["overall"] <= 100.0
    assert result["fluency_level"] in {"low", "medium", "high"}
    assert isinstance(result["recommendations"], list)


def test_pace_target_band() -> None:
    config = load_rubric()

    assert score_pace(_speech(wpm=80.0), config) == 100.0
    assert score_pace(_speech(wpm=20.0), config) is not None
    assert score_pace(_speech(wpm=200.0), config) == 0.0


def test_pause_and_filler_warnings() -> None:
    result = evaluate(_acoustic(), _speech(pause_ratio=0.6, fillers=14.0))
    messages = " ".join(item["message"] for item in result["recommendations"])

    assert "Pauses take" in messages
    assert "filler words" in messages


def test_fluency_level_blend() -> None:
    config = load_rubric()
    high, _ = score_fluency(_speech(pause_ratio=0.3, fillers=5.0), config, level="high")
    low, _ = score_fluency(_speech(pause_ratio=0.3, fillers=5.0), config, level="low")

    assert high is not None and low is not None
    assert high > low


def test_vowel_metrics_override_pitch_fallback() -> None:
    vowel = {"jitter_pct": 0.5, "shimmer_pct": 2.0, "hnr_db": 25.0, "valid": True}
    result = evaluate(_acoustic(), _speech(), vowel=vowel)

    assert result["vocal_stability_approximate"] is False
    assert float(result["scores"]["vocal_stability"]) > 80.0


def test_content_criterion_and_gate() -> None:
    content = {"available": True, "score": 80.0, "recommendations": []}

    result = evaluate(
        _acoustic(), _speech(), content=content, fluency_gated=True
    )

    assert result["scores"]["content"] == 80.0
    assert result["content_available"] is True
    assert result["fluency_gated"] is True
    assert result["overall"] > 0


def test_content_absent_is_renormalised() -> None:
    result = evaluate(_acoustic(), _speech())

    assert result["scores"]["content"] is None
    assert result["content_available"] is False
