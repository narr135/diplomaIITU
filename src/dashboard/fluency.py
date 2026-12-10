"""Fluency-head adapter for the dashboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.analysis.fluency import FluencyModel, NumpyFluencyModel, load_model
from src.config import load_settings


@lru_cache(maxsize=1)
def get_fluency_model() -> FluencyModel | NumpyFluencyModel | None:
    root = Path(load_settings().models_dir)
    json_path = root / "fluency_bundle.json"
    joblib_path = root / "fluency_bundle.joblib"
    if json_path.exists():
        return load_model(json_path)
    if joblib_path.exists():
        return load_model(joblib_path)
    return None


__all__ = ["get_fluency_model"]
