"""Canonical speaker registry (aliases, consent, unassigned recordings)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.config import project_root


@dataclass(frozen=True)
class SpeakerRegistry:
    aliases: dict[str, str] = field(default_factory=dict)
    unassigned: frozenset[str] = frozenset()
    default_consent: bool = True
    consent: dict[str, bool] = field(default_factory=dict)

    def canonical(self, speaker_id: str) -> str:
        return self.aliases.get(speaker_id, speaker_id)

    def is_unassigned(self, speaker_id: str) -> bool:
        return speaker_id in self.unassigned

    def has_consent(self, speaker_id: str) -> bool:
        return bool(self.consent.get(speaker_id, self.default_consent))


def load_registry(path: Path | str | None = None) -> SpeakerRegistry:
    if path is None:
        path = project_root() / "configs" / "speakers.yaml"
    path = Path(path)
    if not path.exists():
        return SpeakerRegistry()

    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping")

    aliases = {str(key): str(value) for key, value in (loaded.get("aliases") or {}).items()}
    unassigned = frozenset(str(value) for value in (loaded.get("unassigned") or []))
    consent = {
        str(key): bool(value) for key, value in (loaded.get("consent") or {}).items()
    }
    return SpeakerRegistry(
        aliases=aliases,
        unassigned=unassigned,
        default_consent=bool(loaded.get("default_consent", True)),
        consent=consent,
    )
