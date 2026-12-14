"""Report assembly and chart rendering."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from src.report import charts


def build_report(
    analysis: dict[str, object],
    *,
    spoof: dict[str, object] | None = None,
    meta: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": analysis.get("duration_s"),
        "evaluation": analysis.get("evaluation", {}),
        "acoustic": analysis.get("acoustic", {}),
        "speech": analysis.get("speech", {}),
        "features": analysis.get("features", []),
        "questions": analysis.get("questions", []),
        "asr": analysis.get("asr", {}),
        "fluency": analysis.get("fluency"),
        "content": analysis.get("content"),
        "timings": analysis.get("timings"),
        "spoof": spoof,
        "meta": meta or {},
    }


def collect_charts(report: dict[str, object]) -> dict[str, object]:
    acoustic = report.get("acoustic", {})
    speech = report.get("speech", {})
    evaluation = report.get("evaluation", {})
    duration = float(report.get("duration_s") or 0.0)
    return {
        "pitch": charts.pitch_figure(acoustic.get("pitch", {})),
        "energy": charts.energy_figure(acoustic.get("energy", {})),
        "mfcc": charts.mfcc_figure(acoustic.get("mfcc", {})),
        "pauses": charts.pause_figure(speech, duration),
        "scores": charts.score_figure(evaluation),
    }


def chart_pngs(report: dict[str, object]) -> dict[str, bytes]:
    figures = collect_charts(report)
    try:
        return {name: charts.figure_png(figure) for name, figure in figures.items()}
    finally:
        for figure in figures.values():
            charts.close(figure)


def write_json(report: dict[str, object], path: Path | str) -> Path:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


__all__ = ["build_report", "chart_pngs", "collect_charts", "write_json"]
