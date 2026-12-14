"""Gradio dashboard for speaking feedback and authenticity checking."""

from __future__ import annotations

import json
import os
import tempfile
import time
from html import escape
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd

from src.analysis.content import load_content_config
from src.analysis.feature_export import export_feature_bundle, parse_questions
from src.analysis.pipeline import analyze_response, analyze_vowel
from src.config import load_settings
from src.dashboard import models as model_registry
from src.dashboard.fluency import get_fluency_model
from src.dashboard.spoof import predict_authenticity
from src.report import build_report, chart_pngs, collect_charts, render_html, render_pdf, write_json
from src.report.charts import pitch_figure

SETTINGS = load_settings()
MODELS_ROOT = SETTINGS.models_dir
DEFAULT_MODEL_PATH = str(model_registry.default_model_path(MODELS_ROOT))
CONTENT_CONFIG = load_content_config()
CONTENT_TASKS = {
    str(task.get("id")): task
    for task in (CONTENT_CONFIG.get("tasks") or [])
    if task.get("id")
}
_ASR = None
_PROGRESS = gr.Progress()

if Path(DEFAULT_MODEL_PATH).suffix != ".onnx":
    print(
        "[model] active detector is the joblib bundle; run `make export-onnx` "
        "for much faster CPU inference.",
        flush=True,
    )


def get_asr():
    global _ASR
    if _ASR is None:
        from src.asr import load_model
        from src.runtime import asr_device, requested_device

        model_size = os.environ.get("DIPLOMA_ASR_MODEL", "base.en")
        device = asr_device()
        compute = os.environ.get(
            "DIPLOMA_ASR_COMPUTE", "int8" if device == "cpu" else "float16"
        )
        if requested_device() in {"rocm", "hip", "amd"} and device == "cpu":
            print(
                "[asr] ROCm has no CTranslate2 backend; using CPU for ASR",
                flush=True,
            )
        try:
            _ASR = load_model(model_size, device=device, compute_type=compute)
        except Exception:
            device = "cpu"
            compute = "int8"
            _ASR = load_model(model_size, device=device, compute_type=compute)
        print(
            f"[asr] model={model_size} device={device} compute={compute} "
            f"threads={os.environ.get('DIPLOMA_ASR_THREADS', 'auto')} "
            f"beam={os.environ.get('DIPLOMA_ASR_BEAM', '1')}",
            flush=True,
        )
    return _ASR


def _model_markdown(model_path: str | Path | None) -> str:
    if not model_path:
        return "### Active model\nNo model selected."
    path = Path(model_path)
    if not path.exists():
        return "### Active model\nModel file is missing; select another model."
    meta_path = path.with_suffix(".onnx.json")
    metadata: dict = {}
    if meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            metadata = {}
    source = "imported" if "imported" in path.parts else "built-in"
    size = path.stat().st_size / 1_000_000
    lines = [
        "### Active model",
        f"**{escape(str(metadata.get('model') or path.stem))}**",
        f"- Feature: `{escape(str(metadata.get('feature', 'unknown')))}`",
        f"- Source: `{source}`",
        f"- Size: {size:.1f} MB",
        f"- Threshold: {metadata.get('threshold', 'n/a')}",
        f"- Scale: {metadata.get('scale', 'n/a')}",
        f"- Created: `{escape(str(metadata.get('generated_at', 'n/a')))}`",
        f"- Training segments: {metadata.get('n_segments', 'n/a')}",
    ]
    return "\n".join(lines)


def _registry_rows() -> list[list[object]]:
    return [
        [row["Name"], row["Source"], row["Size MB"], row["Created"], row["Default"]]
        for row in model_registry.registry_rows(MODELS_ROOT)
    ]


def _report_markdown(report: dict[str, object], entry) -> str:
    lines = ["### Import result", "**Validated**" if report["ok"] else "**Rejected**"]
    for error in report.get("errors", []):
        lines.append(f"- ❌ {escape(str(error))}")
    for warning in report.get("warnings", []):
        lines.append(f"- ⚠️ {escape(str(warning))}")
    smoke = report.get("smoke", [])
    if smoke:
        lines.append("\n| Smoke clip | Decision | Probability |")
        lines.append("|---|---|---|")
        for item in smoke:
            lines.append(
                f"| {escape(str(item['clip']))} | {escape(str(item['decision']))} "
                f"| {item['probability']} |"
            )
    if entry is not None:
        lines.append(
            f"\nImported as **{escape(entry.name)}**. Select it below and press **Activate**."
        )
    return "\n".join(lines)


def _score_markdown(report: dict) -> str:
    evaluation = report["evaluation"]
    level = evaluation.get("fluency_level") or "n/a"
    if evaluation.get("fluency_gated"):
        level = f"{level} (rubric)"
    grade = str(evaluation.get("grade", "")).replace("_", " ").title()
    return (
        f"## {evaluation['overall']:.0f} / 100\n"
        f"**{grade}** &middot; fluency level: **{level}**"
    )


def _metrics_frame(report: dict) -> pd.DataFrame:
    speech = report["speech"]
    pauses = speech["pauses"]
    fillers = speech["fillers"]
    repetitions = speech["repetitions"]
    rows = [
        ("Words", str(speech["n_words"])),
        ("Speaking rate", f"{float(speech['wpm'] or 0):.0f} WPM"),
        ("Articulation rate", f"{float(speech['articulation_rate'] or 0):.0f} WPM"),
        ("Pauses", f"{pauses['count']} ({float(pauses['ratio']) * 100:.0f}% of time)"),
        ("Longest pause", f"{float(pauses['max_s']):.1f} s"),
        ("Fillers", f"{fillers['count']} ({float(fillers['per_minute']):.1f}/min)"),
        ("Repetitions", f"{repetitions['count']} ({float(repetitions['per_minute']):.1f}/min)"),
    ]
    fluency = report.get("fluency")
    if fluency:
        gated = bool(report.get("fluency_gated"))
        suffix = " (gated; rubric used)" if gated else ""
        rows.append(
            (
                "Fluency model",
                f"{fluency.get('level')} (model p={float(fluency.get('probability', 0.0)):.2f}){suffix}",
            )
        )
    content = report.get("content")
    if content and content.get("available"):
        terms = content.get("key_terms", {})
        rows.append(
            (
                "Content",
                f"{float(content.get('score', 0)):.0f}/100 "
                f"(semantic {float(content.get('semantic_score', 0)):.0f}, "
                f"terms {len(terms.get('found', []))}/{int(terms.get('count', 0))})",
            )
        )
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _content_markdown(report: dict) -> str:
    content = report.get("content")
    if not content or not content.get("available"):
        return "### Content\nNo model answer supplied."
    terms = content.get("key_terms", {})
    missing = ", ".join(str(term) for term in terms.get("missing", [])) or "none"
    return (
        f"### Content\n**{float(content.get('score', 0)):.0f} / 100** "
        f"&middot; model-answer coverage {float(content.get('coverage', 0)) * 100:.0f}% "
        f"&middot; relevance {float(content.get('relevance', 0)) * 100:.0f}%\n\n"
        f"Key terms: {len(terms.get('found', []))}/{int(terms.get('count', 0))} found. "
        f"Missing: {missing}"
    )


def _recommendations_markdown(report: dict) -> str:
    lines = []
    for item in report["evaluation"]["recommendations"]:
        icon = "⚠️" if item["severity"] == "warn" else "💡" if item["severity"] == "info" else "✅"
        lines.append(f"{icon} {item['message']}")
    return "\n\n".join(lines)


def _quality_line(spoof: dict | None) -> str:
    if not spoof:
        return ""
    quality = spoof.get("quality") or {}
    if quality.get("ok"):
        return "Input quality is adequate for this estimate."
    reasons = ", ".join(quality.get("reasons") or [])
    return f"⚠️ Low-quality input ({reasons}); treat the estimate with caution."


def _authenticity_markdown(report: dict) -> str:
    spoof = report.get("spoof")
    if not spoof:
        return (
            "### Authenticity\n"
            "No detector model is loaded. Import or select one in the Model tab."
        )
    probability = float(spoof.get("probability") or 0.0) * 100
    decision = str(spoof.get("decision", "unknown")).upper()
    return (
        f"### Authenticity\n**{decision}** &middot; spoof probability {probability:.1f}%\n\n"
        f"{_quality_line(spoof)}\n\n"
        "*Research estimate, not proof of misconduct.*"
    )


def _auth_details(report: dict) -> tuple[pd.DataFrame, str]:
    spoof = report.get("spoof")
    if not spoof:
        return pd.DataFrame(columns=["Start", "End", "Score", "P(spoof)"]), (
            "No detector windows: no authenticity model is loaded."
        )
    rows = [
        {
            "Start": item["start"],
            "End": item["end"],
            "Score": item["score"],
            "P(spoof)": item["probability"],
        }
        for item in spoof.get("per_window", [])
    ]
    quality = spoof.get("quality") or {}
    detail = (
        f"Feature: `{spoof.get('feature')}` &middot; windows: {spoof.get('n_windows')} &middot; "
        f"threshold: {spoof.get('threshold')}\n\n{_quality_line(spoof)}\n\n"
        f"SNR: {quality.get('snr_db')} dB &middot; clipping: {quality.get('clipping_ratio')}"
    )
    return pd.DataFrame(rows), detail


def analyze(
    audio_path: str | None,
    model_path: str | None,
    model_answer: str | None,
    key_terms: str | None,
    question_timing: str | None,
    progress=_PROGRESS,
):
    if not audio_path:
        raise gr.Error("Record or upload a response first.")
    try:
        questions = parse_questions(question_timing)
    except ValueError as error:
        raise gr.Error(f"Question timing: {error}") from error
    progress(0.05, desc="Decoding audio")
    result = analyze_response(
        audio_path,
        get_asr(),
        fluency_model=get_fluency_model(),
        model_answer=model_answer,
        key_terms=key_terms,
        questions=questions,
    )
    progress(0.7, desc="Scoring")
    step = time.perf_counter()
    spoof = predict_authenticity(audio_path, model_path=model_path)
    spoof_seconds = round(time.perf_counter() - step, 2)
    report = build_report(
        result,
        spoof=spoof,
        meta={
            "source": Path(audio_path).name,
            "source_path": str(Path(audio_path).resolve()),
        },
    )
    step = time.perf_counter()
    charts = collect_charts(report)
    chart_seconds = round(time.perf_counter() - step, 2)
    timings = dict(result.get("timings", {}))
    timings["authenticity"] = spoof_seconds
    timings["charts"] = chart_seconds
    timings["wall"] = round(float(timings.get("total", 0.0)) + spoof_seconds + chart_seconds, 2)
    print(f"[timings] {timings}", flush=True)
    auth_frame, auth_detail = _auth_details(report)
    progress(1.0, desc="Done")
    return (
        report,
        _score_markdown(report),
        _metrics_frame(report),
        report["speech"]["highlighted"],
        _recommendations_markdown(report),
        _content_markdown(report),
        charts["pitch"],
        charts["energy"],
        charts["mfcc"],
        charts["pauses"],
        charts["scores"],
        _authenticity_markdown(report),
        auth_frame,
        auth_detail,
    )


def check_vowel(audio_path: str | None):
    if not audio_path:
        raise gr.Error("Record or upload a sustained vowel first.")
    result = analyze_vowel(audio_path)
    stability = result["stability"]
    rows = [
        ("Jitter", f"{stability['jitter_pct']:.3f} %" if stability["jitter_pct"] is not None else "n/a"),
        ("Shimmer", f"{stability['shimmer_pct']:.3f} %" if stability["shimmer_pct"] is not None else "n/a"),
        ("HNR", f"{stability['hnr_db']:.1f} dB" if stability["hnr_db"] is not None else "n/a"),
        ("Median pitch", f"{result['pitch']['median_hz']} Hz" if result["pitch"]["median_hz"] else "n/a"),
    ]
    note = (
        "Valid sustained phonation: jitter and shimmer are meaningful for this recording."
        if stability["valid"]
        else "Could not measure stable phonation. Hold a steady vowel for 4-6 seconds and try again."
    )
    return pd.DataFrame(rows, columns=["Metric", "Value"]), pitch_figure(result["pitch"]), note


def build_files(report: dict | None):
    if not report:
        raise gr.Error("Analyze a response first, then build the report.")
    pngs = chart_pngs(report)
    directory = Path(tempfile.mkdtemp(prefix="speaking_report_"))
    json_path = write_json(report, directory / "report.json")
    html_path = directory / "report.html"
    html_path.write_text(render_html(report, pngs), encoding="utf-8")
    pdf_path = render_pdf(report, directory / "report.pdf", pngs)
    return [str(json_path), str(html_path), str(pdf_path)]


def build_feature_files(report: dict | None, include_egemaps: bool):
    if not report:
        raise gr.Error("Analyze a response first, then export features.")
    directory = Path(tempfile.mkdtemp(prefix="speaking_features_"))
    meta = report.get("meta") if isinstance(report.get("meta"), dict) else {}
    audio_path = meta.get("source_path") if isinstance(meta, dict) else None
    try:
        paths = export_feature_bundle(
            report,
            directory,
            include_egemaps=bool(include_egemaps),
            audio_path=audio_path,
        )
    except Exception as error:  # noqa: BLE001 - surfaced as a UI error
        raise gr.Error(f"Feature export failed: {error}") from error
    return [str(paths["features_csv"]), str(paths["features_json"]),
            str(paths["time_series_csv"]), str(paths["time_series_json"]),
            str(paths["archive"])]


def load_content_preset(name: str | None):
    task = CONTENT_TASKS.get(name or "")
    if task is None:
        return "", ""
    answer = str(task.get("model_answer", ""))
    terms = "\n".join(str(term) for term in task.get("key_terms", []))
    return answer, terms


def export_current_model(model_path: str | None) -> str:
    directory = Path(tempfile.mkdtemp(prefix="model_export_"))
    destination = directory / model_registry.EXPORT_NAME
    try:
        model_registry.export_bundle(
            MODELS_ROOT, destination, Path(model_path) if model_path else None
        )
    except Exception as error:  # noqa: BLE001 - surfaced to the UI
        raise gr.Error(f"Export failed: {error}") from error
    return str(destination)


def _upload_path(item) -> Path:
    if isinstance(item, (str, Path)):
        return Path(item)
    if isinstance(item, dict) and item.get("path"):
        return Path(item["path"])
    for attribute in ("path", "name"):
        value = getattr(item, attribute, None)
        if value:
            return Path(value)
    raise gr.Error(f"Unsupported upload object: {type(item).__name__}")


def import_model_handler(files, name: str | None):
    if isinstance(files, (str, Path, dict)):
        files = [files]
    paths = [_upload_path(item) for item in (files or [])]
    if not paths:
        raise gr.Error("Upload a zip bundle or an .onnx + .onnx.json pair.")
    entry, report = model_registry.import_model(
        MODELS_ROOT, paths, name=(name.strip() or None) if name else None
    )
    choices = model_registry.model_choices(MODELS_ROOT)
    selected = entry.name if entry is not None else None
    return (
        _report_markdown(report, entry),
        _registry_rows(),
        gr.update(choices=choices, value=selected),
    )


def activate_model_handler(name: str | None):
    entries = {entry.name: entry for entry in model_registry.list_models(MODELS_ROOT)}
    entry = entries.get(name or "")
    if entry is None:
        raise gr.Error("Select a model first.")
    return entry.path, _model_markdown(entry.path), _registry_rows()


def set_default_model_handler(name: str | None):
    entries = {entry.name: entry for entry in model_registry.list_models(MODELS_ROOT)}
    entry = entries.get(name or "")
    if entry is None:
        raise gr.Error("Select a model first.")
    model_registry.set_default_model(MODELS_ROOT, Path(entry.path))
    return f"Default model set to **{escape(entry.name)}**.", _registry_rows()


def delete_model_handler(name: str | None, active_path: str | None):
    if not name or name == "Built-in":
        raise gr.Error("The built-in model cannot be deleted.")
    if not model_registry.delete_model(MODELS_ROOT, name):
        raise gr.Error("Model could not be deleted.")
    active = Path(active_path).resolve() if active_path else None
    if active is None or not active.exists():
        active = model_registry.default_model_path(MODELS_ROOT)
    choices = model_registry.model_choices(MODELS_ROOT)
    return (
        str(active),
        _model_markdown(active),
        _registry_rows(),
        gr.update(choices=choices, value=None),
        f"Deleted **{escape(name)}**.",
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Speaking Feedback", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Speaking Feedback\n"
            "Record or upload an oral response. The analysis is local and offline."
        )
        state = gr.State(None)
        active_model = gr.State(DEFAULT_MODEL_PATH)

        with gr.Tab("Response"):
            audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Response recording (aim for 30-90 seconds)",
            )
            with gr.Accordion("Content assessment (optional)", open=False):
                content_preset = gr.Dropdown(
                    choices=list(CONTENT_TASKS), value=None, label="Preset"
                )
                model_answer = gr.Textbox(
                    lines=5, label="Instructor model answer"
                )
                key_terms = gr.Textbox(
                    lines=2,
                    label="Key terms (comma or newline; aliases with |)",
                )
            with gr.Accordion("Question timing (optional)", open=False):
                question_timing = gr.Textbox(
                    lines=3,
                    label="Question boundaries (seconds)",
                    placeholder="Q1 | 0.0 | 4.2\nQ2 | 5.0 | 9.3",
                )
                gr.Markdown(
                    "Format: `id | question start | question end` or "
                    "`question start | question end`. Used for per-answer "
                    "features and response latency."
                )
            analyze_button = gr.Button("Analyze response", variant="primary")
            score = gr.Markdown()
            metrics = gr.Dataframe(headers=["Metric", "Value"], interactive=False, wrap=True)
            transcript = gr.Markdown()
            recommendations = gr.Markdown()
            content_summary = gr.Markdown()
            with gr.Row():
                pitch_plot = gr.Plot(label="Pitch")
                energy_plot = gr.Plot(label="Loudness")
            with gr.Row():
                mfcc_plot = gr.Plot(label="MFCCs")
                pause_plot = gr.Plot(label="Pause timeline")
            score_plot = gr.Plot(label="Criteria")
            auth_summary = gr.Markdown()

        with gr.Tab("Vocal stability"):
            gr.Markdown(
                "Hold **ahh** for 4-6 seconds at a comfortable pitch. Jitter and "
                "shimmer are only meaningful on a sustained vowel."
            )
            vowel_audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Sustained vowel",
            )
            vowel_button = gr.Button("Measure stability", variant="primary")
            vowel_table = gr.Dataframe(headers=["Metric", "Value"], interactive=False)
            vowel_plot = gr.Plot(label="Pitch contour")
            vowel_note = gr.Markdown()

        with gr.Tab("Report"):
            gr.Markdown(
                "Build a downloadable report (JSON, self-contained HTML and PDF) "
                "from the last analyzed response."
            )
            report_button = gr.Button("Build report files", variant="primary")
            report_files = gr.File(file_count="multiple", label="Downloads")
            gr.Markdown(
                "### Feature and time-series export\n"
                "CSV/JSON tables for the whole response, question answers, "
                "5/10/20 s windows, before/after prolonged pauses, and "
                "beginning/middle/end. The ZIP contains `features.csv`, "
                "`features.json`, `time_series.csv` and `time_series.json`."
            )
            egemaps_checkbox = gr.Checkbox(
                label="Include eGeMAPS 88 features (development image; slower)",
                value=False,
            )
            features_button = gr.Button("Export features")
            features_files = gr.File(file_count="multiple", label="Feature downloads")

        with gr.Tab("Authenticity"):
            gr.Markdown(
                "Human-vs-AI estimate for the last response. This is a research "
                "model and can be wrong; it is not proof of misconduct. "
                "Switch the active detector in the **Model** tab."
            )
            auth_detail = gr.Markdown()
            auth_windows = gr.Dataframe(
                headers=["Start", "End", "Score", "P(spoof)"],
                interactive=False,
                wrap=True,
            )

        with gr.Tab("Model"):
            model_info = gr.Markdown(_model_markdown(DEFAULT_MODEL_PATH))
            with gr.Row():
                export_button = gr.Button("Export current model")
                export_file = gr.File(label="Model bundle download")

            gr.Markdown(
                "### Import a model\n"
                "Upload the exported zip, or an `.onnx` + `.onnx.json` pair. "
                "The model is checked and smoke-tested before it is registered."
            )
            import_files = gr.File(
                file_count="multiple",
                file_types=[".zip", ".onnx", ".json"],
                type="filepath",
                label="Model files",
            )
            import_name = gr.Textbox(label="Name (optional)")
            import_button = gr.Button("Validate & import", variant="primary")
            import_report = gr.Markdown()

            registry = gr.Dataframe(
                headers=["Name", "Source", "Size MB", "Created", "Default"],
                value=_registry_rows(),
                interactive=False,
                wrap=True,
            )
            initial_choices = model_registry.model_choices(MODELS_ROOT)
            initial_entry = next(
                (
                    entry
                    for entry in model_registry.list_models(MODELS_ROOT)
                    if Path(entry.path).resolve() == Path(DEFAULT_MODEL_PATH).resolve()
                ),
                None,
            )
            model_select = gr.Dropdown(
                choices=initial_choices,
                value=initial_entry.name if initial_entry else (initial_choices[0] if initial_choices else None),
                label="Model",
            )
            with gr.Row():
                activate_button = gr.Button("Activate")
                default_button = gr.Button("Set as default")
                delete_button = gr.Button("Delete imported")
            model_status = gr.Markdown()

        analyze_button.click(
            analyze,
            inputs=[audio, active_model, model_answer, key_terms, question_timing],
            outputs=[
                state,
                score,
                metrics,
                transcript,
                recommendations,
                content_summary,
                pitch_plot,
                energy_plot,
                mfcc_plot,
                pause_plot,
                score_plot,
                auth_summary,
                auth_windows,
                auth_detail,
            ],
        )
        content_preset.change(
            load_content_preset,
            inputs=content_preset,
            outputs=[model_answer, key_terms],
        )
        vowel_button.click(
            check_vowel,
            inputs=vowel_audio,
            outputs=[vowel_table, vowel_plot, vowel_note],
        )
        report_button.click(build_files, inputs=state, outputs=report_files)
        features_button.click(
            build_feature_files,
            inputs=[state, egemaps_checkbox],
            outputs=features_files,
        )

        export_button.click(export_current_model, inputs=active_model, outputs=export_file)
        import_button.click(
            import_model_handler,
            inputs=[import_files, import_name],
            outputs=[import_report, registry, model_select],
        )
        activate_button.click(
            activate_model_handler,
            inputs=model_select,
            outputs=[active_model, model_info, registry],
        )
        default_button.click(
            set_default_model_handler,
            inputs=model_select,
            outputs=[model_status, registry],
        )
        delete_button.click(
            delete_model_handler,
            inputs=[model_select, active_model],
            outputs=[active_model, model_info, registry, model_select, model_status],
        )

        gr.Markdown(
            "Scoring is formative feedback. Thresholds are calibrated on the "
            "student corpus and can be adjusted in `configs/rubric.yaml`."
        )
    return demo


def main() -> int:
    demo = build_demo()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=os.environ.get("DASHBOARD_HOST", "0.0.0.0"),
        server_port=int(os.environ.get("DASHBOARD_PORT", "7860")),
        share=False,
        show_api=False,
        max_file_size="1gb",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
