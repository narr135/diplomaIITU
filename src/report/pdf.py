"""PDF report via fpdf2 (clean, text-first layout)."""

from __future__ import annotations

import tempfile
from pathlib import Path


def _latin(text: object) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


class _ReportPDF:
    def __init__(self, report: dict[str, object]) -> None:
        from fpdf import FPDF

        self.report = report
        self.pdf = FPDF(format="A4")
        self.pdf.set_auto_page_break(auto=True, margin=16)
        self.pdf.set_margins(16, 16, 16)
        self.pdf.add_page()
        self.pdf.set_title("Speaking Feedback Report")

    def _heading(self, text: str) -> None:
        self.pdf.ln(4)
        self.pdf.set_font("Helvetica", "B", 13)
        self.pdf.set_text_color(15, 23, 42)
        self.pdf.cell(0, 8, _latin(text), new_x="LMARGIN", new_y="NEXT")
        self.pdf.set_font("Helvetica", "", 10)

    def _body(self, text: str) -> None:
        self.pdf.set_font("Helvetica", "", 10)
        self.pdf.set_text_color(31, 41, 55)
        self.pdf.multi_cell(0, 5.5, _latin(text), new_x="LMARGIN", new_y="NEXT")

    def _table(self, headers: list[str], rows: list[list[str]], widths: list[float]) -> None:
        self.pdf.set_font("Helvetica", "B", 9)
        self.pdf.set_fill_color(241, 245, 249)
        for header, width in zip(headers, widths, strict=True):
            self.pdf.cell(width, 7, _latin(header), border=0, fill=True)
        self.pdf.ln()
        self.pdf.set_font("Helvetica", "", 9)
        for row in rows:
            for value, width in zip(row, widths, strict=True):
                self.pdf.cell(width, 6.5, _latin(value), border="B")
            self.pdf.ln()

    def build(self) -> object:
        evaluation = self.report.get("evaluation", {})
        speech = self.report.get("speech", {})
        pauses = speech.get("pauses", {})
        fillers = speech.get("fillers", {})
        repetitions = speech.get("repetitions", {})
        spoof = self.report.get("spoof")

        self.pdf.set_font("Helvetica", "B", 20)
        self.pdf.set_text_color(15, 23, 42)
        self.pdf.cell(0, 10, "Speaking Feedback Report", new_x="LMARGIN", new_y="NEXT")
        self.pdf.set_font("Helvetica", "", 9)
        self.pdf.set_text_color(100, 116, 139)
        meta = f"Generated {self.report.get('generated_at', '')}"
        if self.report.get("duration_s") is not None:
            meta += f"  |  {float(self.report['duration_s']):.1f} s recording"
        self.pdf.cell(0, 6, _latin(meta), new_x="LMARGIN", new_y="NEXT")

        self._heading("Overall")
        self.pdf.set_font("Helvetica", "B", 28)
        self.pdf.set_text_color(37, 99, 235)
        overall = float(evaluation.get("overall", 0))
        self.pdf.cell(22, 12, f"{overall:.0f}")
        self.pdf.set_font("Helvetica", "", 11)
        self.pdf.set_text_color(71, 85, 105)
        self.pdf.cell(0, 12, _latin(f"/ 100  ({evaluation.get('grade', '')})".replace("_", " ")), new_x="LMARGIN", new_y="NEXT")
        self._body("Formative feedback, not an official grade.")
        fluency = self.report.get("fluency")
        if fluency:
            self._body(
                f"Fluency model: {fluency.get('level')} "
                f"(model probability {float(fluency.get('probability', 0.0)):.2f})"
            )

        self._heading("Criteria")
        rows = [
            [name.replace("_", " ").title(), f"{float(value):.0f}"]
            for name, value in evaluation.get("scores", {}).items()
            if value is not None
        ]
        self._table(["Criterion", "Score"], rows, [120, 30])

        self._heading("Recommendations")
        for item in evaluation.get("recommendations", []):
            self._body(f"- {item.get('message', '')}")

        self._heading("Speech")
        rows = [
            ["Words", str(speech.get("n_words", 0))],
            ["Speaking rate (WPM)", f"{float(speech.get('wpm') or 0):.0f}"],
            ["Articulation rate (WPM)", f"{float(speech.get('articulation_rate') or 0):.0f}"],
            ["Pause ratio", f"{float(pauses.get('ratio') or 0) * 100:.1f}%"],
            ["Pauses (count)", str(pauses.get("count", 0))],
            ["Longest pause (s)", f"{float(pauses.get('max_s') or 0):.1f}"],
            ["Fillers (count)", str(fillers.get("count", 0))],
            ["Fillers per minute", f"{float(fillers.get('per_minute') or 0):.1f}"],
            ["Repetitions (count)", str(repetitions.get("count", 0))],
            ["Repetitions per minute", f"{float(repetitions.get('per_minute') or 0):.1f}"],
        ]
        self._table(["Metric", "Value"], rows, [90, 60])

        content = self.report.get("content")
        if content and content.get("available"):
            self._heading("Content")
            terms = content.get("key_terms", {})
            content_rows = [
                ["Content score", f"{float(content.get('score', 0)):.0f} / 100"],
                ["Semantic score", f"{float(content.get('semantic_score', 0)):.0f} / 100"],
                ["Model-answer coverage", f"{float(content.get('coverage', 0)) * 100:.0f}%"],
                ["Response relevance", f"{float(content.get('relevance', 0)) * 100:.0f}%"],
                ["Whole-answer cosine", f"{float(content.get('semantic_similarity', 0)):.2f}"],
                ["Key terms found", f"{len(terms.get('found', []))} / {int(terms.get('count', 0))}"],
            ]
            self._table(["Metric", "Value"], content_rows, [90, 60])
            missing = terms.get("missing", [])
            if missing:
                self._body("Missing key terms: " + ", ".join(str(term) for term in missing))

        transcript = speech.get("highlighted") or speech.get("transcript")
        if transcript:
            self._heading("Transcript")
            self._body(str(transcript))

        charts = self.report.get("_charts", {})
        for name, title in (
            ("pitch", "Pitch contour"),
            ("energy", "Loudness"),
            ("scores", "Criteria"),
            ("mfcc", "MFCCs"),
            ("pauses", "Speech / pause timeline"),
        ):
            png = charts.get(name)
            if not png:
                continue
            self._heading(title)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
                handle.write(png)
                path = Path(handle.name)
            try:
                self.pdf.image(str(path), w=170)
            finally:
                path.unlink(missing_ok=True)

        if spoof:
            self._heading("Authenticity check")
            probability = float(spoof.get("probability", 0)) * 100
            self._body(
                f"Decision: {str(spoof.get('decision', '')).upper()}  |  "
                f"Spoof probability: {probability:.1f}%"
            )
            self._body(
                "This estimate comes from a research model trained on student "
                "recordings and synthetic speech. It can be wrong, especially on "
                "poor-quality audio, and is not proof of misconduct."
            )

        self.pdf.set_font("Helvetica", "I", 8)
        self.pdf.set_text_color(148, 163, 184)
        self.pdf.cell(0, 8, "Speaking Feedback Report - offline analysis", new_x="LMARGIN", new_y="NEXT")
        return self.pdf


def render_pdf(report: dict[str, object], output: Path, charts_png: dict[str, bytes] | None = None) -> Path:
    with_charts = dict(report)
    with_charts["_charts"] = charts_png or {}
    pdf = _ReportPDF(with_charts).build()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output))
    return output


__all__ = ["render_pdf"]
