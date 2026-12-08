"""Fluency-head adapter for the dashboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.analysis.fluency import FluencyModel, load_model
from src.config import load_settings


@lru_cache(maxsize=1)
def get_fluency_model() -> FluencyModel | None:
    path = Path(load_settings().models_dir) / "fluency_bundle.joblib"
    if not path.exists():
        return None
    return load_model(path)


__all__ = ["get_fluency_model"]
