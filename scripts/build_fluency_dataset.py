#!/usr/bin/env python3
"""Build fluency features from Speechocean762 (OpenSLR 101, CC BY 4.0).

    python3 -m scripts.build_fluency_dataset --workers 8

Writes ``data/external/speechocean762/features.parquet``.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.analysis.acoustic import energy_analysis, mfcc_analysis, pitch_analysis
from src.analysis.fluency import features_from_acoustic, level_from_score
from src.audio import read_audio
from src.preprocess.normalize import resample_audio

SAMPLE_RATE = 16000


def _job(item: tuple[str, str, str, str, str, dict]) -> dict[str, object] | None:
    utterance, path, text, split, speaker, scores = item
    try:
        samples, sample_rate = read_audio(Path(path))
    except Exception:
        return None
    mono = samples[:, 0] if samples.ndim == 2 else samples
    if sample_rate != SAMPLE_RATE:
        mono = resample_audio(mono, sample_rate, SAMPLE_RATE)
    duration = float(mono.size / SAMPLE_RATE)
    if duration < 0.5:
        return None

    acoustic = {
        "pitch": pitch_analysis(mono, SAMPLE_RATE),
        "energy": energy_analysis(mono, SAMPLE_RATE),
        "mfcc": mfcc_analysis(mono, SAMPLE_RATE, include_matrix=False),
    }
    n_words = len(str(text).split())
    wpm = n_words / duration * 60.0
    features = features_from_acoustic(acoustic, wpm)
    fluency = float(scores.get("fluency", 0.0))
    return {
        "utterance": utterance,
        "split": split,
        "speaker": speaker,
        "duration_s": round(duration, 3),
        "n_words": n_words,
        "wpm": round(wpm, 2),
        "fluency": fluency,
        "prosodic": float(scores.get("prosodic", 0.0)),
        "accuracy": float(scores.get("accuracy", 0.0)),
        "total": float(scores.get("total", 0.0)),
        "level": level_from_score(fluency),
        **{key: round(float(value), 4) for key, value in features.items()},
    }


def _read_split_map(root: Path) -> dict[str, tuple[str, str]]:
    mapping: dict[str, tuple[str, str]] = {}
    for split in ("train", "test"):
        path = root / split / "utt2spk"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                mapping[parts[0]] = (split, parts[1])
    return mapping


def _scores_path(root: Path) -> Path | None:
    for candidate in (root / "scores.json", root / "resource" / "scores.json"):
        if candidate.exists():
            return candidate
    return None


def _locate(root: Path, archive: Path) -> Path:
    if (root / "WAVE").exists() and _scores_path(root) is not None:
        return root
    nested = root / "speechocean762"
    if (nested / "WAVE").exists() and _scores_path(nested) is not None:
        return nested
    if archive.exists():
        print(f"extracting {archive}")
        with tarfile.open(archive) as handle:
            handle.extractall(root.parent, filter="data")
        if (root / "WAVE").exists() and _scores_path(root) is not None:
            return root
        if (nested / "WAVE").exists() and _scores_path(nested) is not None:
            return nested
    raise FileNotFoundError(f"could not find WAVE/ and scores.json under {root}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/external/speechocean762"))
    parser.add_argument(
        "--archive", type=Path, default=Path("data/external/speechocean762.tar.gz")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/external/speechocean762/features.parquet"),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    root = _locate(args.root, args.archive)
    scores_path = _scores_path(root)
    if scores_path is None:
        raise FileNotFoundError(f"scores.json missing under {root}")
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    split_map = _read_split_map(root)

    wave_dir = root / "WAVE"
    files = {
        path.stem: path
        for pattern in ("*.WAV", "*.wav")
        for path in wave_dir.glob(f"SPEAKER*/{pattern}")
    }
    print(f"utterances: {len(scores)}  audio: {len(files)}  splits: {len(split_map)}")

    items = []
    for utterance, payload in scores.items():
        path = files.get(utterance)
        if path is None:
            continue
        split, speaker = split_map.get(utterance, ("unknown", path.parent.name))
        items.append(
            (utterance, str(path), str(payload.get("text", "")), split, speaker, payload)
        )
    if args.limit:
        items = items[: args.limit]

    rows: list[dict[str, object]] = []
    if args.workers <= 1:
        for item in tqdm(items, desc="features", unit="clip"):
            row = _job(item)
            if row:
                rows.append(row)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in tqdm(
                pool.map(_job, items, chunksize=16), total=len(items), desc="features", unit="clip"
            ):
                if row:
                    rows.append(row)

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)

    summary = {
        "clips": len(frame),
        "speakers": int(frame["speaker"].nunique()) if not frame.empty else 0,
        "splits": frame["split"].value_counts().to_dict() if not frame.empty else {},
        "levels": frame["level"].value_counts().to_dict() if not frame.empty else {},
        "wpm": {
            "median": round(float(frame["wpm"].median()), 1) if not frame.empty else None,
            "p10": round(float(frame["wpm"].quantile(0.1)), 1) if not frame.empty else None,
            "p90": round(float(frame["wpm"].quantile(0.9)), 1) if not frame.empty else None,
        },
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
