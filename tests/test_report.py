"""Report rendering: JSON, HTML and PDF."""

from __future__ import annotations

import json
from pathlib import Path

from src.analysis.rubric import evaluate
from src.analysis.speech import analyze_speech, highlight_transcript
from src.report import build_report, chart_pngs, render_html, render_pdf, write_json


def _word(text: str, start: float, end: float) -> dict[str, object]:
    return {"word": text, "start": start, "end": end}


def _analysis() -> dict[str, object]:
    words = [
        _word("Um", 0.5, 0.8),
        _word("I", 1.0, 1.2),
        _word("think", 1.2, 1.5),
        _word("the", 2.2, 2.4),
        _word("answer", 2.4, 2.9),
        _word("is", 4.0, 4.2),
        _word("clear", 4.2, 4.8),
    ]
    speech = analyze_speech(words, audio_duration_s=6.0)
    speech["highlighted"] = highlight_transcript(speech)
    acoustic = {
        "pitch": {
            "semitone_std": 3.0,
            "voiced_ratio": 0.6,
            "contour": {"times": [0.0, 1.0, 2.0], "hz": [120.0, None, 140.0]},
        },
        "energy": {
            "std_db": 3.0,
            "contour": {"times": [0.0, 1.0, 2.0], "db": [-20.0, -12.0, -18.0]},
        },
        "mfcc": {
            "matrix": [[float(index + frame) for frame in range(10)] for index in range(40)],
            "mean": [0.0] * 40,
            "std": [0.0] * 40,
            "n_frames": 10,
        },
        "quality": {"ok": True, "reasons": [], "clipping_ratio": 0.0},
    }
    content = {
        "available": True,
        "score": 82.0,
        "semantic_score": 80.0,
        "coverage": 0.75,
        "relevance": 0.9,
        "semantic_similarity": 0.6,
        "key_terms": {
            "found": ["answer"],
            "missing": ["detail"],
            "count": 2,
            "coverage": 0.5,
        },
        "recommendations": [],
    }
    evaluation = evaluate(acoustic, speech, content=content)
    return {
        "duration_s": 6.0,
        "acoustic": acoustic,
        "speech": speech,
        "asr": {"language": "en", "text": "um i think the answer is clear", "n_words": 7},
        "content": content,
        "evaluation": evaluation,
    }


def test_build_and_render_html(tmp_path: Path) -> None:
    report = build_report(_analysis(), meta={"source": "unit"})
    pngs = chart_pngs(report)

    html = render_html(report, pngs)

    assert "Speaking Feedback Report" in html
    assert "data:image/png;base64," in html
    assert "Recommendations" in html
    assert "Content" in html
    assert "Missing key terms" in html
    assert "um" in html.lower()


def test_write_json_and_pdf(tmp_path: Path) -> None:
    report = build_report(_analysis())
    pngs = chart_pngs(report)

    json_path = write_json(report, tmp_path / "report.json")
    pdf_path = render_pdf(report, tmp_path / "report.pdf", pngs)

    assert json.loads(json_path.read_text(encoding="utf-8"))["duration_s"] == 6.0
    assert pdf_path.exists()
    assert pdf_path.read_bytes()[:4] == b"%PDF"
    assert pdf_path.stat().st_size > 1000
