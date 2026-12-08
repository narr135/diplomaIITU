"""Shared audio IO, probing and level helpers.

Kept dependency-light so it works both in the container and on the host
(``soundfile`` is preferred, ``ffprobe`` is the fallback for probing).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".opus",
    ".aac",
    ".wma",
    ".mov",
    ".mp4",
}


def iter_audio_files(data_dir: Path) -> Iterable[Path]:
    for path in sorted(Path(data_dir).rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            yield path


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def probe_ffprobe(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {}
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        payload = json.loads(proc.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return {}

    stream = next((s for s in payload.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = payload.get("format", {})
    return {
        "duration_s": _as_float(fmt.get("duration")) or _as_float(stream.get("duration")),
        "sample_rate": _as_int(stream.get("sample_rate")),
        "channels": _as_int(stream.get("channels")),
        "codec": stream.get("codec_name") or fmt.get("format_name"),
    }


def probe_soundfile(path: Path) -> dict[str, Any]:
    try:
        import soundfile as sf
    except ImportError:
        return {}
    try:
        info = sf.info(str(path))
    except Exception:
        return {}
    return {
        "duration_s": float(info.duration),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "codec": info.format,
    }


def probe_audio(path: Path) -> dict[str, Any]:
    info = probe_ffprobe(path)
    if info.get("duration_s") is None:
        fallback = probe_soundfile(path)
        info = {**fallback, **{k: v for k, v in info.items() if v is not None}}
    return info


def read_audio(path: Path, dtype: str = "float32") -> tuple[np.ndarray, int]:
    """Return ``(samples, sample_rate)`` with samples shaped ``(n, channels)``."""
    import soundfile as sf

    samples, sample_rate = sf.read(str(path), always_2d=True, dtype=dtype)
    return np.asarray(samples), int(sample_rate)


def rms_dbfs(samples: np.ndarray) -> float:
    values = np.asarray(samples, dtype=np.float64)
    if values.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(values))))
    return 20.0 * float(np.log10(max(rms, 1e-12)))


def channel_rms_dbfs(samples: np.ndarray) -> list[float]:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    return [rms_dbfs(values[:, channel]) for channel in range(values.shape[1])]


def pick_active_channel(samples: np.ndarray) -> int:
    return int(np.argmax(channel_rms_dbfs(samples)))
