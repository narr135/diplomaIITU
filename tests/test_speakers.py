"""Speaker registry aliases / consent / unassigned behaviour."""

from __future__ import annotations

from pathlib import Path

from src.speakers import load_registry


def test_registry_defaults_when_missing(tmp_path: Path) -> None:
    registry = load_registry(tmp_path / "missing.yaml")
    assert registry.canonical("anything") == "anything"
    assert registry.default_consent is True
    assert registry.is_unassigned("anything") is False


def test_registry_aliases_and_consent(tmp_path: Path) -> None:
    path = tmp_path / "speakers.yaml"
    path.write_text(
        """
default_consent: true
aliases:
  tolendi_erkebu: tolendi_erkebulan
unassigned: [img_7506]
consent:
  someone: false
""",
        encoding="utf-8",
    )
    registry = load_registry(path)

    assert registry.canonical("tolendi_erkebu") == "tolendi_erkebulan"
    assert registry.canonical("other") == "other"
    assert registry.is_unassigned("img_7506") is True
    assert registry.has_consent("someone") is False
    assert registry.has_consent("other") is True
