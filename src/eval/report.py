"""Evaluation artefacts: metrics JSON, per-fold CSV, scores CSV and a DET plot.

These are machine-readable results, not prose.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def _jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_outputs(
    output_dir: Path,
    *,
    summary: dict[str, object],
    per_fold: list[dict[str, object]],
    scores: pd.DataFrame,
    det: tuple[np.ndarray, np.ndarray] | None,
    title: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": output_dir / "metrics.json",
        "per_fold": output_dir / "per_fold.csv",
        "scores": output_dir / "scores.csv",
    }

    payload = {key: _jsonable(value) for key, value in summary.items()}
    paths["metrics"].write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame(per_fold).to_csv(paths["per_fold"], index=False)
    scores.to_csv(paths["scores"], index=False)

    if det is not None:
        paths["det"] = output_dir / "det.png"
        _plot_det(paths["det"], det[0], det[1], title)
    return paths


def _plot_det(path: Path, far: np.ndarray, frr: np.ndarray, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    # Probit axes: the standard DET layout, where a decent detector's curve is
    # readable even when the EER is a few percent.
    far = np.clip(np.asarray(far, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    frr = np.clip(np.asarray(frr, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    ticks = np.asarray([0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0])
    positions = norm.ppf(ticks / 100.0)

    figure, axis = plt.subplots(figsize=(5.2, 4.6))
    axis.plot(norm.ppf(far), norm.ppf(frr), color="#1f77b4", linewidth=1.8, label="detector")
    axis.plot(
        positions, positions, linestyle="--", color="grey", linewidth=1.0, label="EER line"
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{tick:g}%" for tick in ticks])
    axis.set_yticks(positions)
    axis.set_yticklabels([f"{tick:g}%" for tick in ticks])
    axis.set_xlabel("False acceptance rate")
    axis.set_ylabel("False rejection rate")
    axis.set_xlim(norm.ppf(0.001), norm.ppf(0.5))
    axis.set_ylim(norm.ppf(0.001), norm.ppf(0.5))
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend(loc="upper right", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
