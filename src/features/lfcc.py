"""LFCC frame features for the GMM baseline.

Linear-frequency cepstral coefficients: a linear (not mel) triangular
filterbank on the power spectrum, log, DCT-II, then the first ``n_ceps``
coefficients (c0 dropped) plus their first-order deltas. c0 is dropped because
it mostly carries gain/channel information, which the detector should not rely
on.

Frames are stored as a flat array plus offsets so a whole corpus fits in one
``.npz`` file.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_WORKERS = 8
FRAME_LEN = 400  # 25 ms at 16 kHz
HOP_LEN = 160  # 10 ms at 16 kHz
NFFT = 512
N_FILTERS = 30
N_CEPS = 20
MAX_FRAMES = 400
FEATURE_DIM = 2 * N_CEPS  # static + delta


@lru_cache(maxsize=8)
def _filterbank(
    sample_rate: int,
    nfft: int = NFFT,
    n_filters: int = N_FILTERS,
) -> np.ndarray:
    fmax = sample_rate / 2.0
    points = np.linspace(0.0, fmax, n_filters + 2)
    bins = np.floor((nfft + 1) * points / sample_rate).astype(int)
    bins = np.maximum.accumulate(bins)
    for index in range(1, bins.size):
        if bins[index] <= bins[index - 1]:
            bins[index] = bins[index - 1] + 1
    bins = np.minimum(bins, nfft // 2)

    bank = np.zeros((n_filters, nfft // 2 + 1), dtype=np.float64)
    for index in range(n_filters):
        left, center, right = bins[index], bins[index + 1], bins[index + 2]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for frequency in range(left, min(center, bank.shape[1])):
            bank[index, frequency] = (frequency - left) / (center - left)
        for frequency in range(center, min(right, bank.shape[1])):
            bank[index, frequency] = (right - frequency) / (right - center)
    return bank


def _delta(features: np.ndarray, width: int = 2) -> np.ndarray:
    if features.shape[0] < 2 * width + 1:
        return np.zeros_like(features)
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")
    denominator = 2.0 * sum(order * order for order in range(1, width + 1))
    output = np.zeros_like(features)
    for order in range(1, width + 1):
        output += order * (
            padded[width + order : width + order + features.shape[0]]
            - padded[width - order : width - order + features.shape[0]]
        )
    return output / denominator


def lfcc_frames(
    signal: np.ndarray,
    sample_rate: int = 16000,
    *,
    frame_len: int = FRAME_LEN,
    hop_len: int = HOP_LEN,
    nfft: int = NFFT,
    n_filters: int = N_FILTERS,
    n_ceps: int = N_CEPS,
) -> np.ndarray:
    from scipy.fft import dct

    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size < frame_len:
        values = np.pad(values, (0, frame_len - values.size))

    count = 1 + (values.size - frame_len) // hop_len
    strides = (values.strides[0] * hop_len, values.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        values, shape=(count, frame_len), strides=strides
    )
    windowed = frames * np.hamming(frame_len)
    spectrum = np.abs(np.fft.rfft(windowed, n=nfft, axis=1)) ** 2
    energies = spectrum @ _filterbank(sample_rate, nfft, n_filters).T
    log_energies = np.log(np.maximum(energies, 1e-10))
    cepstra = dct(log_energies, type=2, norm="ortho", axis=1)[:, 1 : n_ceps + 1]
    deltas = _delta(cepstra)
    return np.concatenate([cepstra, deltas], axis=1).astype(np.float32)


@dataclass(frozen=True)
class FrameSpec:
    segment_id: str
    path: str
    start_s: float
    end_s: float


def _resolve(path: str, root: Path | None) -> Path:
    candidate = Path(path)
    if root is not None and not candidate.is_absolute():
        return Path(root) / candidate
    return candidate


def _extract_recording(job: tuple[str, list[FrameSpec]]) -> list[tuple[str, np.ndarray]]:
    import soundfile as sf

    path, specs = job
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples[:, 0].astype(np.float64)
    rows: list[tuple[str, np.ndarray]] = []
    for spec in specs:
        start = max(0, int(round(spec.start_s * sample_rate)))
        end = min(mono.size, int(round(spec.end_s * sample_rate)))
        frames = lfcc_frames(mono[start:end], sample_rate)
        if frames.shape[0] > MAX_FRAMES:
            frames = frames[:MAX_FRAMES]
        if frames.shape[0] == 0:
            frames = np.zeros((1, FEATURE_DIM), dtype=np.float32)
        rows.append((spec.segment_id, frames))
    return rows


def extract_lfcc_frames(
    manifest,
    output: Path,
    *,
    root: Path | None = None,
    workers: int = DEFAULT_WORKERS,
) -> dict[str, int]:
    """Extract LFCC frames and write ``segment_ids`` / ``offsets`` / ``frames``."""
    groups: dict[str, list[FrameSpec]] = {}
    for row in manifest.itertuples(index=False):
        resolved = str(_resolve(str(row.path), root))
        groups.setdefault(resolved, []).append(
            FrameSpec(
                segment_id=str(row.segment_id),
                path=resolved,
                start_s=float(row.start_s),
                end_s=float(row.end_s),
            )
        )
    if not groups:
        raise ValueError("manifest has no segments")
    jobs = [(path, specs) for path, specs in groups.items()]

    rows: list[tuple[str, np.ndarray]] = []
    if workers <= 1 or len(jobs) == 1:
        for job in jobs:
            rows.extend(_extract_recording(job))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for chunk in pool.map(_extract_recording, jobs):
                rows.extend(chunk)

    segment_ids = np.array([segment_id for segment_id, _ in rows], dtype=str)
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    for index, (_, frames) in enumerate(rows):
        offsets[index + 1] = offsets[index] + frames.shape[0]
    stacked = np.concatenate([frames for _, frames in rows], axis=0).astype(np.float32)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, segment_ids=segment_ids, offsets=offsets, frames=stacked)
    return {
        "segments": len(rows),
        "frames": int(stacked.shape[0]),
        "dim": int(stacked.shape[1]),
        "bytes": int(stacked.nbytes),
    }
