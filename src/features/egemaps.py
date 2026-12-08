"""eGeMAPSv02 functionals via openSMILE.

One 88-dimensional vector per fixed-size segment. Work is parallelised across
recordings so each normalised WAV is decoded once.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_WORKERS = 8
MIN_SEGMENT_S = 0.1

_SMILE = None


def _smile():
    global _SMILE
    if _SMILE is None:
        import opensmile

        _SMILE = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    return _SMILE


def feature_names() -> list[str]:
    return list(_smile().feature_names)


def extract_egemaps_from_signal(samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """eGeMAPS functionals for one in-memory waveform."""
    smile = _smile()
    values = smile.process_signal(
        np.asarray(samples, dtype=np.float32).reshape(-1), sample_rate
    ).to_numpy(dtype=np.float32)
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    return np.where(np.isfinite(vector), vector, 0.0)


@dataclass(frozen=True)
class SegmentSpec:
    segment_id: str
    path: str
    start_s: float
    end_s: float


def _resolve(path: str, root: Path | None) -> Path:
    candidate = Path(path)
    if root is not None and not candidate.is_absolute():
        return Path(root) / candidate
    return candidate


def group_specs(
    manifest: pd.DataFrame, root: Path | None = None
) -> dict[str, list[SegmentSpec]]:
    groups: dict[str, list[SegmentSpec]] = {}
    for row in manifest.itertuples(index=False):
        resolved = str(_resolve(str(row.path), root))
        groups.setdefault(resolved, []).append(
            SegmentSpec(
                segment_id=str(row.segment_id),
                path=resolved,
                start_s=float(row.start_s),
                end_s=float(row.end_s),
            )
        )
    return groups


def _extract_recording(job: tuple[str, list[SegmentSpec]]) -> list[tuple[str, np.ndarray]]:
    import soundfile as sf

    path, specs = job
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples[:, 0]
    smile = _smile()
    names = list(smile.feature_names)
    rows: list[tuple[str, np.ndarray]] = []
    minimum = int(MIN_SEGMENT_S * sample_rate)

    for spec in specs:
        start = max(0, int(round(spec.start_s * sample_rate)))
        end = min(mono.size, int(round(spec.end_s * sample_rate)))
        chunk = mono[start:end]
        if chunk.size >= minimum:
            values = smile.process_signal(chunk, sample_rate).to_numpy(dtype=np.float32)
            vector = values.reshape(-1)
        else:
            vector = np.full(len(names), np.nan, dtype=np.float32)
        rows.append((spec.segment_id, vector))
    return rows


def extract_egemaps(
    manifest: pd.DataFrame,
    output: Path,
    *,
    root: Path | None = None,
    workers: int = DEFAULT_WORKERS,
) -> pd.DataFrame:
    """Extract eGeMAPS for every segment in ``manifest`` and write a parquet."""
    groups = group_specs(manifest, root)
    if not groups:
        raise ValueError("manifest has no segments")
    jobs = list(groups.items())

    rows: list[tuple[str, np.ndarray]] = []
    if workers <= 1 or len(jobs) == 1:
        for job in jobs:
            rows.extend(_extract_recording(job))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for chunk in pool.map(_extract_recording, jobs):
                rows.extend(chunk)

    names = feature_names()
    frame = pd.DataFrame([vector for _, vector in rows], columns=names, dtype=np.float32)
    frame.insert(0, "segment_id", [segment_id for segment_id, _ in rows])
    frame = frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return frame
