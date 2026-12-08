"""Report artefacts: JSON, standalone HTML and PDF."""

from src.report.builder import build_report, chart_pngs, collect_charts, write_json
from src.report.html import render_html
from src.report.pdf import render_pdf

__all__ = [
    "build_report",
    "chart_pngs",
    "collect_charts",
    "render_html",
    "render_pdf",
    "write_json",
]
