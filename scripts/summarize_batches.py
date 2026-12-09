#!/usr/bin/env python3
"""Per-batch EER breakdown from evaluation score dumps.

Maps human recordings to AUDIO1/AUDIO2 using human.csv and clones to their
source speaker's batch, then computes EER for each batch independently.

    python3 -m scripts.summarize_batches
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_settings
from src.eval.metrics import eer

COLUMNS = [
    "report",
    "protocol",
    "model",
    "feature",
    "batch",
    "generator",
    "n_bonafide",
    "n_spoof",
    "eer",
    "auc",
]


def _batch_maps(human_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    frame = pd.read_csv(human_path)
    recording_batch: dict[str, str] = {}
    speaker_batches: dict[str, set[str]] = {}
    for row in frame.itertuples(index=False):
        rel = str(row.rel_path)
        batch = rel.split("/", 1)[0] if "/" in rel else "unknown"
        recording_batch[str(row.recording_id)] = batch
        speaker_batches.setdefault(str(row.speaker_id), set()).add(batch)
    speaker_batch = {
        speaker: (next(iter(batches)) if len(batches) == 1 else "mixed")
        for speaker, batches in speaker_batches.items()
    }
    return recording_batch, speaker_batch


def _score_rows(
    frame: pd.DataFrame,
    recording_batch: dict[str, str],
    speaker_batch: dict[str, str],
) -> list[dict[str, object]]:
    human = frame[frame["label"] == 0].copy()
    human["batch"] = human["recording_id"].astype(str).map(recording_batch).fillna("unknown")
    spoof = frame[frame["label"] == 1].copy()
    spoof["batch"] = spoof["group_id"].astype(str).map(
        lambda group: "piper" if group.startswith("piper") else speaker_batch.get(group, "unknown")
    )

    rows: list[dict[str, object]] = []
    for batch in ("AUDIO1", "AUDIO2", "all"):
        human_subset = human if batch == "all" else human[human["batch"] == batch]
        if human_subset.empty:
            continue
        spoof_subset = spoof if batch == "all" else spoof[spoof["batch"] == batch]
        if spoof_subset.empty:
            continue
        groups = ["all", *sorted(spoof_subset["generator"].astype(str).unique())]
        for generator in groups:
            attacks = spoof_subset if generator == "all" else spoof_subset[
                spoof_subset["generator"] == generator
            ]
            if attacks.empty:
                continue
            values = np.concatenate(
                [
                    human_subset["score"].to_numpy(dtype=np.float64),
                    attacks["score"].to_numpy(dtype=np.float64),
                ]
            )
            labels = np.concatenate(
                [np.zeros(len(human_subset), dtype=int), np.ones(len(attacks), dtype=int)]
            )
            result = eer(values, labels)
            rows.append(
                {
                    "batch": batch,
                    "generator": generator,
                    "n_bonafide": result.n_bonafide,
                    "n_spoof": result.n_spoof,
                    "eer": round(result.eer, 6),
                    "auc": round(result.auc, 6),
                }
            )
    return rows


def summarize(reports: list[Path], human_path: Path) -> pd.DataFrame:
    recording_batch, speaker_batch = _batch_maps(human_path)
    rows: list[dict[str, object]] = []
    for report in reports:
        metrics_path = report / "metrics.json"
        scores_path = report / "scores.csv"
        if not metrics_path.exists() or not scores_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        frame = pd.read_csv(scores_path)
        for row in _score_rows(frame, recording_batch, speaker_batch):
            rows.append(
                {
                    "report": report.name,
                    "protocol": metrics.get("protocol"),
                    "model": metrics.get("model"),
                    "feature": metrics.get("feature"),
                    **row,
                }
            )
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame(rows)[COLUMNS].sort_values(
        ["protocol", "feature", "model", "batch", "generator"]
    ).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports",
        type=Path,
        nargs="*",
        default=sorted(settings.reports_dir.glob("eval_corpus_matched_*")),
    )
    parser.add_argument(
        "--human", type=Path, default=settings.manifests_dir / "human.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=settings.reports_dir / "batch_breakdown.csv"
    )
    args = parser.parse_args(argv)

    frame = summarize(list(args.reports), args.human)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    if frame.empty:
        print("no evaluation reports found")
    else:
        view = frame[frame["generator"] == "all"].copy()
        view["eer"] = view["eer"].map(lambda value: f"{value:.4f}")
        print(
            view[["protocol", "feature", "model", "batch", "n_spoof", "eer"]].to_string(
                index=False
            )
        )
    print(f"output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
