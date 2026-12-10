"""Authenticity adapter for the dashboard (loads the active ONNX model)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.config import load_settings
from src.dashboard.models import default_model_path
from src.inference import load_predictor


@lru_cache(maxsize=8)
def _load_cached(path: str, modified_ns: int):
    return load_predictor(Path(path))


def get_predictor(model_path: str | Path | None = None):
    root = load_settings().models_dir
    path = Path(model_path) if model_path else default_model_path(root)
    if not path.exists():
        return None
    try:
        return _load_cached(str(path.resolve()), path.stat().st_mtime_ns)
    except Exception as error:  # noqa: BLE001 - missing runtime dependency/model
        print(f"[model] could not load detector: {error}", flush=True)
        return None


def predict_authenticity(
    audio_path: str | Path, model_path: str | Path | None = None
) -> dict[str, object] | None:
    predictor = get_predictor(model_path)
    if predictor is None:
        return None
    from src.analysis.pipeline import load_audio

    samples = load_audio(audio_path)
    return predictor.predict_waveform(samples)


__all__ = ["get_predictor", "predict_authenticity"]
