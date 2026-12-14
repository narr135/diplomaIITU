"""Dashboard handlers and component construction (no server launch)."""

from __future__ import annotations

import pandas as pd

from src.analysis.rubric import evaluate
from src.analysis.speech import analyze_speech, highlight_transcript
from src.dashboard.app import (
    _auth_details,
    _authenticity_markdown,
    _content_markdown,
    _metrics_frame,
    _recommendations_markdown,
    _score_markdown,
    build_demo,
    build_feature_files,
)
from src.report import build_report


def _report(spoof: dict | None = None) -> dict:
    words = [
        {"word": "Um", "start": 0.5, "end": 0.8},
        {"word": "I", "start": 1.0, "end": 1.2},
        {"word": "think", "start": 1.2, "end": 1.5},
        {"word": "so", "start": 2.4, "end": 2.6},
        {"word": "yes", "start": 2.6, "end": 3.0},
    ]
    speech = analyze_speech(words, audio_duration_s=4.0)
    speech["highlighted"] = highlight_transcript(speech)
    acoustic = {
        "pitch": {"semitone_std": 3.0, "voiced_ratio": 0.6, "contour": {"times": [], "hz": []}},
        "energy": {"std_db": 3.0, "contour": {"times": [], "db": []}},
        "mfcc": {"matrix": [], "mean": [0.0] * 40, "std": [0.0] * 40, "n_frames": 0},
        "quality": {"ok": True, "reasons": [], "clipping_ratio": 0.0, "snr_db": 25.0},
    }
    evaluation = evaluate(acoustic, speech)
    return build_report(
        {"duration_s": 4.0, "acoustic": acoustic, "speech": speech,
         "asr": {"language": "en", "text": "um i think so yes", "n_words": 5},
         "evaluation": evaluation},
        spoof=spoof,
    )


def test_handlers_render_expected_text() -> None:
    report = _report()
    spoof_report = _report(
        {
            "probability": 0.2,
            "decision": "bonafide",
            "score": -0.5,
            "threshold": -0.4,
            "n_windows": 2,
            "feature": "egemaps",
            "quality": {"ok": True, "reasons": [], "snr_db": 25.0, "clipping_ratio": 0.0},
            "per_window": [
                {"start": 0.0, "end": 2.0, "score": -0.4, "probability": 0.3},
                {"start": 2.0, "end": 4.0, "score": -0.6, "probability": 0.1},
            ],
        }
    )

    assert "/ 100" in _score_markdown(report)
    assert isinstance(_metrics_frame(report), pd.DataFrame)
    assert _recommendations_markdown(report)
    assert "No detector model is loaded" in _authenticity_markdown(report)
    assert "BONAFIDE" in _authenticity_markdown(spoof_report)

    frame, detail = _auth_details(spoof_report)
    assert len(frame) == 2
    assert "egemaps" in detail


def test_build_demo_constructs_blocks() -> None:
    demo = build_demo()
    assert type(demo).__name__ == "Blocks"


def test_feature_export_handler_returns_files() -> None:
    files = build_feature_files(_report(), False)
    assert len(files) == 5
    assert any(path.endswith("features.csv") for path in files)
    assert any(path.endswith("feature_export.zip") for path in files)


def test_content_handlers() -> None:
    report = _report()
    report["content"] = {
        "available": True,
        "score": 78.0,
        "semantic_score": 75.0,
        "coverage": 0.7,
        "relevance": 0.8,
        "semantic_similarity": 0.55,
        "key_terms": {
            "found": ["answer"],
            "missing": ["detail"],
            "count": 2,
            "coverage": 0.5,
        },
        "recommendations": [],
    }

    assert "78 / 100" in _content_markdown(report)
    assert "Content" in _content_markdown(report)
    assert "Content" in _metrics_frame(report)["Metric"].tolist()
