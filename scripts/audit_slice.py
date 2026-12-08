#!/usr/bin/env python3
"""Audit a segment manifest before it is used for evaluation.

The audit is deliberately conservative: it fails on anything that would make a
metric meaningless (duplicate ids, groups straddling folds, wrong labels, files
referenced but missing) and reports the composition otherwise.

Usage::

    python3 -m scripts.audit_slice \
        --manifest data/manifests/segments_slice.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.config import load_settings


def _resolve(path: Path, root: Path | None) -> Path:
    if root is not None and not path.is_absolute():
        return root / path
    return path


def audit(manifest_path: Path, root: Path | None = None) -> dict[str, object]:
    frame = pd.read_csv(manifest_path)
    required = {"segment_id", "path", "label", "fold", "group_id", "generator"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{manifest_path} is missing columns: {sorted(missing)}")

    money = frame["label"].astype(int)
    generators = frame["generator"].astype(str)
    groups = frame["group_id"].astype(str)

    duplicates = int(frame["segment_id"].duplicated().sum())

    group_folds = frame.groupby("group_id")["fold"].nunique()
    spanning = int((group_folds > 1).sum())

    expected = (generators != "human").astype(int)
    label_mismatches = int((money != expected).sum())

    missing_files: list[str] = []
    for raw in frame["path"].astype(str).unique():
        if not _resolve(Path(raw), root).exists():
            missing_files.append(raw)

    # Clones must keep the source speaker's group *and* fold.
    human_folds: dict[str, set[int]] = {}
    human = frame[generators == "human"]
    for group, fold in zip(human["group_id"].astype(str), human["fold"], strict=True):
        human_folds.setdefault(group, set()).add(int(fold))

    clone_mismatches = 0
    for generator in sorted(set(generators) - {"human", "piper"}):
        subset = frame[generators == generator]
        for group, fold in zip(
            subset["group_id"].astype(str), subset["fold"], strict=True
        ):
            source_folds = human_folds.get(group, set())
            if not source_folds or int(fold) not in source_folds:
                clone_mismatches += 1

    by_generator = {str(k): int(v) for k, v in generators.value_counts().items()}
    by_fold_generator = {
        str(int(fold)): {
            str(name): int(count)
            for name, count in subset["generator"].value_counts().items()
        }
        for fold, subset in frame.groupby("fold")
    }

    checks = {
        "duplicate_segment_ids": duplicates,
        "groups_spanning_folds": spanning,
        "label_mismatches": label_mismatches,
        "missing_files": len(missing_files),
        "clone_group_mismatches": clone_mismatches,
    }
    ok = not any(checks.values())

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "ok": ok,
        "n_segments": int(len(frame)),
        "n_recordings": int(frame["recording_id"].nunique())
        if "recording_id" in frame.columns
        else int(frame["segment_id"].nunique()),
        "n_groups": int(groups.nunique()),
        "generators": by_generator,
        "channels": (
            {
                str(name): int(count)
                for name, count in frame["channel"].astype(str).value_counts().items()
            }
            if "channel" in frame.columns
            else {}
        ),
        "attack_generators": sorted(set(generators) - {"human"}),
        "folds": by_fold_generator,
        "class_balance": {
            "bonafide": int((money == 0).sum()),
            "spoof": int((money == 1).sum()),
        },
        "checks": checks,
        "missing_file_examples": sorted(missing_files)[:5],
    }


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.manifests_dir / "segments_slice.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.reports_dir / "slice_audit.json",
    )
    args = parser.parse_args(argv)

    manifest = args.manifest
    if not manifest.is_absolute():
        manifest = settings.root / manifest
    report = audit(manifest, root=settings.root)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("ok", "n_segments", "n_groups", "generators", "checks")
            },
            indent=2,
        )
    )
    print(f"output: {args.output}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
