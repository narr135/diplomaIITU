"""Channel/codec simulation to match synthetic speech to the recording domain.

The students' files are phone/laptop recordings that have been through an AAC
codec and carry room tone. Synthesised speech is clean PCM, so a detector can
separate the classes on channel alone. This module degrades synthetic audio
with the same ingredients:

* an AAC encode/decode round-trip (codec smearing, band limiting),
* additive room tone sampled from *other folds* of the human corpus,
* a level re-normalisation afterwards.

Nothing here uses labels; it is domain adaptation, not supervision.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from src.audio import rms_dbfs
from src.preprocess.normalize import resample_audio

DEFAULT_WORK_RATE = 48_000
DEFAULT_BITRATES = (64_000, 96_000, 128_000)
DEFAULT_SNR_DB = (20.0, 34.0)
DEFAULT_CHUNK_S = 4.0
DEFAULT_MAX_CHUNKS_PER_RECORDING = 3
DEFAULT_MIN_GAP_S = 0.3
DEFAULT_NOISE_CEILING_DBFS = -45.0


def active_level_dbfs(
    samples: np.ndarray,
    sample_rate: int,
    frame_s: float = 0.02,
    active_floor_dbfs: float = -50.0,
) -> float:
    """Mean level of speech-active frames (mirrors ``rms_normalize``)."""
    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    frame = max(1, int(round(sample_rate * frame_s)))
    count = values.size // frame
    if count == 0:
        return rms_dbfs(values)
    frames = values[: count * frame].reshape(count, frame)
    db = 10.0 * np.log10(np.maximum(np.mean(np.square(frames), axis=1), 1e-24))
    floor = max(active_floor_dbfs, float(np.percentile(db, 10)) + 10.0)
    active = db[db > floor]
    level = float(active.mean()) if active.size else float(db.mean())
    return level


def aac_roundtrip(
    samples: np.ndarray,
    sample_rate: int,
    bitrate: int = 128_000,
    *,
    work_rate: int = DEFAULT_WORK_RATE,
) -> np.ndarray:
    """Encode to AAC and decode back, returning audio at ``sample_rate``."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for channel matching")
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return values.copy()

    import soundfile as sf

    work = resample_audio(values, sample_rate, work_rate)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "in.wav"
        encoded = Path(directory) / "encoded.m4a"
        decoded = Path(directory) / "decoded.wav"
        sf.write(str(source), work, work_rate, subtype="PCM_16")
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(source),
                "-c:a", "aac", "-b:a", str(int(bitrate)), str(encoded),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(encoded),
                "-ac", "1", "-ar", str(work_rate), str(decoded),
            ],
            check=True,
        )
        audio, rate = sf.read(str(decoded), always_2d=True, dtype="float32")

    return resample_audio(audio[:, 0], rate, sample_rate)


def add_noise(
    samples: np.ndarray,
    sample_rate: int,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add a noise bed scaled to ``snr_db`` below the speech-active level."""
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    bed_source = np.asarray(noise, dtype=np.float32).reshape(-1)
    if values.size == 0 or bed_source.size == 0:
        return values.copy()

    if bed_source.size < values.size:
        repeats = int(np.ceil(values.size / bed_source.size))
        bed_source = np.tile(bed_source, repeats)
    start = int(rng.integers(0, bed_source.size - values.size + 1))
    bed = bed_source[start : start + values.size]

    speech_level = active_level_dbfs(values, sample_rate)
    bed_level = rms_dbfs(bed)
    gain = 10.0 ** ((speech_level - snr_db - bed_level) / 20.0)
    return (values + bed * gain).astype(np.float32)


def channel_match(
    samples: np.ndarray,
    sample_rate: int,
    *,
    noise_bank: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    bitrate: int | None = None,
    snr_db: float | None = None,
) -> np.ndarray:
    """Apply codec + room-tone degradation with randomised parameters."""
    generator = rng if rng is not None else np.random.default_rng(1337)
    chosen_bitrate = int(bitrate) if bitrate is not None else int(
        generator.choice(DEFAULT_BITRATES)
    )
    degraded = aac_roundtrip(samples, sample_rate, chosen_bitrate)
    if noise_bank is not None and len(noise_bank) > 0:
        chosen_snr = (
            float(snr_db) if snr_db is not None else float(generator.uniform(*DEFAULT_SNR_DB))
        )
        noise = noise_bank[int(generator.integers(0, len(noise_bank)))]
        degraded = add_noise(degraded, sample_rate, noise, chosen_snr, generator)
    return degraded


def extract_noise_chunks(
    samples: np.ndarray,
    sample_rate: int,
    regions: list,
    *,
    window_s: float = DEFAULT_CHUNK_S,
    max_chunks: int = DEFAULT_MAX_CHUNKS_PER_RECORDING,
    min_gap_s: float = DEFAULT_MIN_GAP_S,
    ceiling_dbfs: float = DEFAULT_NOISE_CEILING_DBFS,
) -> list[np.ndarray]:
    """Return low-energy ``window_s`` chunks from the gaps between speech regions."""
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration_s = values.size / sample_rate
    boundaries: list[tuple[float, float]] = []
    previous_end = 0.0
    for region in regions:
        boundaries.append((previous_end, region.start_s))
        previous_end = region.end_s
    boundaries.append((previous_end, duration_s))

    chunks: list[np.ndarray] = []
    for gap_start, gap_end in boundaries:
        if gap_end - gap_start < window_s + min_gap_s:
            continue
        start_s = gap_start + 0.2
        while start_s + window_s <= gap_end and len(chunks) < max_chunks:
            low = int(round(start_s * sample_rate))
            high = low + int(round(window_s * sample_rate))
            chunk = values[low:high]
            if chunk.size == int(round(window_s * sample_rate)) and rms_dbfs(chunk) <= ceiling_dbfs:
                chunks.append(chunk.copy())
            start_s += window_s
    return chunks


def build_noise_bank(
    manifest,
    processed_root: Path,
    *,
    max_total: int = 240,
    seed: int = 1337,
) -> dict[str, np.ndarray]:
    """Collect room tone from human recordings into one array per corpus."""
    from src.audio import read_audio
    from src.preprocess.vad import detect_speech

    rows = manifest
    if "split" in rows.columns:
        rows = rows[rows["split"].astype(str) != "exclude"]
    rows = rows[rows["fold"].astype(int) >= 0]

    chunks: list[np.ndarray] = []
    groups: list[str] = []
    folds: list[int] = []
    sample_rate = 0

    for row in rows.itertuples(index=False):
        if len(chunks) >= max_total:
            break
        path = processed_root / str(row.speaker_id) / f"{row.recording_id}.wav"
        if not path.exists():
            continue
        samples, sample_rate = read_audio(path)
        mono = samples[:, 0]
        regions = detect_speech(mono, sample_rate)
        for chunk in extract_noise_chunks(mono, sample_rate, regions):
            chunks.append(chunk)
            groups.append(str(row.speaker_id))
            folds.append(int(row.fold))

    if not chunks:
        raise ValueError("no noise chunks found; check processed paths and VAD")

    return {
        "chunks": np.stack(chunks).astype(np.float32),
        "groups": np.asarray(groups, dtype=str),
        "folds": np.asarray(folds, dtype=np.int64),
        "sample_rate": np.asarray(sample_rate, dtype=np.int64),
    }


def save_noise_bank(path: Path, bank: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **bank)


def load_noise_bank(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def noise_for_fold(bank: dict[str, np.ndarray], fold: int) -> np.ndarray:
    """Noise chunks from *other* folds, so test speakers cannot leak their room tone."""
    folds = bank["folds"]
    mask = folds != fold
    chunks = bank["chunks"][mask] if mask.any() else bank["chunks"]
    return chunks


__all__ = [
    "DEFAULT_BITRATES",
    "DEFAULT_SNR_DB",
    "aac_roundtrip",
    "active_level_dbfs",
    "add_noise",
    "build_noise_bank",
    "channel_match",
    "extract_noise_chunks",
    "load_noise_bank",
    "noise_for_fold",
    "save_noise_bank",
]
