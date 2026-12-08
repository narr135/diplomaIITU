"""Project-wide path and configuration resolution.

Paths come from ``configs/paths.yaml`` and can be overridden with environment
variables (``DIPLOMA_ROOT``, ``DIPLOMA_DATA_DIR``). Relative paths are always
resolved against the project root, so the same config works on the host and
inside the container (``/workspace``).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Canonical columns for every manifest CSV in the project.
MANIFEST_COLUMNS = [
    "path",  # relative to project root
    "label",  # 0 = bonafide, 1 = spoof
    "generator",  # "human" or TTS/system name
    "speaker_id",
    "text",
    "duration_s",
    "split",  # train / dev / test
    "source",  # dataset name or "own"
]

LABELS = {"bonafide": 0, "spoof": 1}

_ENV_PATTERN = re.compile(
    r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}"
)


def _expand_env(value: str) -> str:
    """Expand ``${VAR}`` / ``${VAR:-default}`` (unlike ``os.path.expandvars``)."""

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        default = match.group("default")
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        return match.group(0)

    return _ENV_PATTERN.sub(replace, value)


def project_root() -> Path:
    """Project root, overridable with ``DIPLOMA_ROOT`` (``/workspace`` in Docker)."""
    env = os.environ.get("DIPLOMA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    root: Path
    dataset_dir: Path
    data_dir: Path
    manifests_dir: Path
    processed_dir: Path
    synthetic_dir: Path
    models_dir: Path
    reports_dir: Path

    def ensure_dirs(self) -> None:
        """Create the writable project directories (never touches the raw data)."""
        for path in (
            self.manifests_dir,
            self.processed_dir,
            self.synthetic_dir,
            self.models_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: Path | str | None = None) -> Settings:
    root = project_root()
    cfg_path = Path(config_path) if config_path is not None else root / "configs" / "paths.yaml"

    raw: dict[str, Any] = {}
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{cfg_path} must contain a YAML mapping")
        raw = loaded

    def resolve(key: str, default: str) -> Path:
        value = raw.get(key, default)
        if not isinstance(value, str):
            raise TypeError(f"{key} in {cfg_path} must be a string, got {type(value)!r}")
        path = Path(_expand_env(value)).expanduser()
        return path if path.is_absolute() else (root / path).resolve()

    dataset_override = os.environ.get("DIPLOMA_DATA_DIR")
    dataset_dir = (
        Path(dataset_override).expanduser().resolve()
        if dataset_override
        else resolve("dataset_dir", "DATASET")
    )

    return Settings(
        root=root,
        dataset_dir=dataset_dir,
        data_dir=resolve("data_dir", "data"),
        manifests_dir=resolve("manifests_dir", "data/manifests"),
        processed_dir=resolve("processed_dir", "data/processed"),
        synthetic_dir=resolve("synthetic_dir", "data/synthetic"),
        models_dir=resolve("models_dir", "models"),
        reports_dir=resolve("reports_dir", "reports"),
    )
