"""Feature extractors on synthetic audio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.features.egemaps import extract_egemaps
from src.features.lfcc import FEATURE_DIM, extract_lfcc_frames, lfcc_frames


def _write_mono(path: Path, sample_rate: int = 16000, duration_s: float = 2.0) -> Path:
    t = np.arange(int(sample_rate * duration_s)) / sample_rate
    signal = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), signal, sample_rate)
    return path


def _manifest(path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_id": ["s0", "s1"],
            "path": [str(path), str(path)],
            "start_s": [0.0, 0.5],
            "end_s": [1.0, 1.5],
        }
    )


def test_lfcc_shape_and_finiteness() -> None:
    signal = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000).astype(np.float32)
    frames = lfcc_frames(signal, 16000)
    assert frames.shape == (98, FEATURE_DIM)
    assert np.isfinite(frames).all()


def test_lfcc_is_gain_invariant_without_c0() -> None:
    signal = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000).astype(np.float32)
    loud = lfcc_frames(signal, 16000)
    quiet = lfcc_frames(0.25 * signal, 16000)
    assert np.allclose(loud, quiet, atol=1e-4)


def test_extract_egemaps_writes_parquet(tmp_path: Path) -> None:
    audio = _write_mono(tmp_path / "audio.wav")
    output = tmp_path / "features.parquet"

    frame = extract_egemaps(_manifest(audio), output, workers=1)

    assert output.exists()
    assert frame.shape == (2, 89)  # segment_id + 88 eGeMAPS functionals
    assert frame["segment_id"].tolist() == ["s0", "s1"]
    assert np.isfinite(frame.drop(columns=["segment_id"]).to_numpy()).all()


def test_extract_lfcc_offsets_and_ids(tmp_path: Path) -> None:
    audio = _write_mono(tmp_path / "audio.wav")
    output = tmp_path / "lfcc.npz"

    stats = extract_lfcc_frames(_manifest(audio), output, workers=1)
    data = np.load(output, allow_pickle=False)

    assert stats["segments"] == 2
    assert data["segment_ids"].tolist() == ["s0", "s1"]
    assert data["offsets"].tolist() == [0, 98, 196]
    assert data["frames"].shape == (196, FEATURE_DIM)
    assert data["offsets"][-1] == data["frames"].shape[0]
