#!/usr/bin/env python3
"""Aggregate every evaluation report into one comparison table.

Reads ``reports/eval_*/metrics.json`` (pooled segment/recording EER) and the
matching ``scores.csv`` (per-generator EER against the bonafide class), then
writes ``reports/summary.csv``.

Usage::

    python3 -m scripts.summarize_evaluations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_settings
from src.eval.metrics import cluster_bootstrap_ci, eer

COLUMNS = [
    "slice",
    "feature",
    "model",
    "protocol",
    "scope",
    "level",
    "n_bonafide",
    "n_spoof",
    "eer",
    "eer_ci_low",
    "eer_ci_high",
    "auc",
    "min_dcf",
    "report",
]


def _slice_tag(manifest: str) -> str:
    return Path(manifest).stem.removeprefix("segments_")


def _pooled_rows(metrics_path: Path, data: dict) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for level in ("segment", "recording"):
        result = data.get(f"{level}_level")
        if not result:
            continue
        low, high = result.get("eer_ci95", [float("nan"), float("nan")])
        rows.append(
            {
                "slice": _slice_tag(str(data.get("manifest", ""))),
                "feature": data.get("feature"),
                "model": data.get("model"),
                "protocol": data.get("protocol"),
                "scope": "pooled",
                "level": level,
                "n_bonafide": result.get("n_bonafide"),
                "n_spoof": result.get("n_spoof"),
                "eer": result.get("eer"),
                "eer_ci_low": low,
                "eer_ci_high": high,
                "auc": result.get("auc"),
                "min_dcf": result.get("min_dcf"),
                "report": metrics_path.parent.name,
            }
        )
    return rows


def _generator_rows(metrics_path: Path, data: dict, bootstrap: int) -> list[dict[str, object]]:
    scores_path = metrics_path.parent / "scores.csv"
    if not scores_path.exists():
        return []
    frame = pd.read_csv(scores_path)
    if not {"score", "label", "generator", "group_id"} <= set(frame.columns):
        return []

    human = frame[frame["generator"] == "human"]
    generators = sorted(set(frame["generator"].astype(str)) - {"human"})
    rows: list[dict[str, object]] = []
    for generator in generators:
        attack = frame[frame["generator"] == generator]
        values = np.concatenate(
            [human["score"].to_numpy(dtype=np.float64), attack["score"].to_numpy(dtype=np.float64)]
        )
        labels = np.concatenate([np.zeros(len(human), dtype=int), np.ones(len(attack), dtype=int)])
        groups = np.concatenate(
            [human["group_id"].astype(str).to_numpy(), attack["group_id"].astype(str).to_numpy()]
        )
        result = eer(values, labels)
        low, high = cluster_bootstrap_ci(
            values, labels, groups, n_boot=bootstrap, seed=1337
        )
        rows.append(
            {
                "slice": _slice_tag(str(data.get("manifest", ""))),
                "feature": data.get("feature"),
                "model": data.get("model"),
                "protocol": data.get("protocol"),
                "scope": f"generator:{generator}",
                "level": "segment",
                "n_bonafide": result.n_bonafide,
                "n_spoof": result.n_spoof,
                "eer": result.eer,
                "eer_ci_low": low,
                "eer_ci_high": high,
                "auc": result.auc,
                "min_dcf": result.min_dcf,
                "report": metrics_path.parent.name,
            }
        )
    return rows


def summarize(reports_dir: Path, *, bootstrap: int = 400) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for metrics_path in sorted(reports_dir.glob("eval_*/metrics.json")):
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.extend(_pooled_rows(metrics_path, data))
        rows.extend(_generator_rows(metrics_path, data, bootstrap))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    frame = frame[COLUMNS]
    return frame.sort_values(
        ["slice", "protocol", "feature", "model", "scope", "level"]
    ).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=settings.reports_dir)
    parser.add_argument(
        "--output", type=Path, default=settings.reports_dir / "summary.csv"
    )
    parser.add_argument("--bootstrap", type=int, default=400)
    args = parser.parse_args(argv)

    frame = summarize(args.reports_dir, bootstrap=args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    if frame.empty:
        print("no evaluation reports found")
    else:
        view = frame[frame["level"] == "segment"].copy()
        view["eer"] = view["eer"].map(lambda value: f"{value:.4f}")
        view["eer_ci"] = [
            f"{low:.3f}-{high:.3f}"
            for low, high in zip(view["eer_ci_low"], view["eer_ci_high"], strict=True)
        ]
        print(
            view[
                ["slice", "protocol", "feature", "model", "scope", "n_spoof", "eer", "eer_ci"]
            ].to_string(index=False)
        )
    print(f"output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
