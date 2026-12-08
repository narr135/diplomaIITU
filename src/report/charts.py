"""Matplotlib figures for the report and dashboard."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ACCENT = "#2563eb"
WARN = "#ea580c"
GOOD = "#16a34a"
NEUTRAL = "#64748b"


def _style(axis) -> None:
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(labelsize=8)


def pitch_figure(pitch: dict[str, object]) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 2.4))
    contour = pitch.get("contour", {})
    times = np.asarray(contour.get("times", []), dtype=np.float64)
    values = np.asarray(
        [np.nan if value is None else float(value) for value in contour.get("hz", [])],
        dtype=np.float64,
    )
    axis.plot(times, values, color=ACCENT, linewidth=1.2)
    axis.set_title("Pitch contour", fontsize=9, loc="left")
    axis.set_xlabel("Time (s)", fontsize=8)
    axis.set_ylabel("F0 (Hz)", fontsize=8)
    _style(axis)
    figure.tight_layout()
    return figure


def energy_figure(energy: dict[str, object]) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 2.2))
    contour = energy.get("contour", {})
    times = np.asarray(contour.get("times", []), dtype=np.float64)
    values = np.asarray(contour.get("db", []), dtype=np.float64)
    axis.plot(times, values, color=NEUTRAL, linewidth=1.0)
    axis.set_title("Loudness", fontsize=9, loc="left")
    axis.set_xlabel("Time (s)", fontsize=8)
    axis.set_ylabel("dBFS", fontsize=8)
    _style(axis)
    figure.tight_layout()
    return figure


def mfcc_figure(mfcc: dict[str, object]) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 2.8))
    matrix = np.asarray(mfcc.get("matrix", []), dtype=np.float64)
    if matrix.ndim == 2 and matrix.size:
        image = axis.imshow(matrix, aspect="auto", origin="lower", cmap="magma")
        figure.colorbar(image, ax=axis, pad=0.01, fraction=0.04)
    axis.set_title("MFCCs", fontsize=9, loc="left")
    axis.set_xlabel("Frame", fontsize=8)
    axis.set_ylabel("Coefficient", fontsize=8)
    axis.tick_params(labelsize=7)
    figure.tight_layout()
    return figure


def pause_figure(speech: dict[str, object], duration_s: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6.4, 1.5))
    words = speech.get("words", [])
    events = speech.get("pauses", {}).get("events", [])
    word_spans = [
        (float(item["start"]), float(item["end"]) - float(item["start"])) for item in words
    ]
    pause_spans = [
        (float(item["start"]), float(item["duration_s"])) for item in events
    ]
    if word_spans:
        axis.broken_barh(word_spans, (0.25, 0.3), facecolors=ACCENT, edgecolors="none")
    if pause_spans:
        axis.broken_barh(pause_spans, (0.65, 0.3), facecolors=WARN, edgecolors="none")
    axis.set_ylim(0.1, 1.0)
    axis.set_yticks([0.4, 0.8])
    axis.set_yticklabels(["speech", "pauses"], fontsize=8)
    axis.set_xlim(0, max(duration_s, 1.0))
    axis.set_title("Speech / pause timeline", fontsize=9, loc="left")
    axis.set_xlabel("Time (s)", fontsize=8)
    _style(axis)
    figure.tight_layout()
    return figure


def score_figure(evaluation: dict[str, object]) -> plt.Figure:
    scores = evaluation.get("scores", {})
    labels = [key for key, value in scores.items() if value is not None]
    values = [float(scores[key]) for key in labels]
    colors = [GOOD if value >= 75 else WARN if value >= 60 else "#dc2626" for value in values]

    figure, axis = plt.subplots(figsize=(6.0, 2.4))
    positions = np.arange(len(labels))
    axis.barh(positions, values, color=colors, height=0.55)
    axis.set_yticks(positions)
    axis.set_yticklabels([label.replace("_", " ").title() for label in labels], fontsize=8)
    axis.set_xlim(0, 100)
    axis.invert_yaxis()
    for position, value in zip(positions, values, strict=True):
        axis.text(min(value + 2, 98), position, f"{value:.0f}", va="center", fontsize=8)
    axis.set_title("Criteria (0-100)", fontsize=9, loc="left")
    _style(axis)
    figure.tight_layout()
    return figure


def figure_png(figure: plt.Figure, *, dpi: int = 140) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def close(figure: plt.Figure) -> None:
    plt.close(figure)


__all__ = [
    "close",
    "energy_figure",
    "figure_png",
    "mfcc_figure",
    "pause_figure",
    "pitch_figure",
    "score_figure",
]
