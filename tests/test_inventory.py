"""Smoke tests for configuration and the dataset inventory."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from scripts.inventory_dataset import build_inventory, parse_speaker, slugify
from src.config import load_settings


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("Abdil'gafurov_Suhrat.MOV", ("Abdil'gafurov_Suhrat", None)),
        ("Gor'kov_Nader-1.MOV", ("Gor'kov_Nader", 1)),
        ("Zoldasbaj_Karina_3.MOV", ("Zoldasbaj_Karina", 3)),
        ("Tolendi_Erkebulan-2.MOV", ("Tolendi_Erkebulan", 2)),
        ("Ivanov_Ivan", ("Ivanov_Ivan", None)),
        # parenthesised takes used by the new batch
        ("Akmyrza Merey (1)", ("Akmyrza Merey", 1)),
        ("Akmyrza Merey (2)", ("Akmyrza Merey", 2)),
        # 4-digit camera ids must not be treated as a take number
        ("IMG_7506.MOV", ("IMG_7506", None)),
        # take numbers above 20 are not stripped
        ("Ivanov_Ivan_21", ("Ivanov_Ivan_21", None)),
        ("Ivanov_Ivan (21)", ("Ivanov_Ivan (21)", None)),
    ],
)
def test_parse_speaker(stem: str, expected: tuple[str, int | None]) -> None:
    assert parse_speaker(stem) == expected


def test_slugify_is_unicode_safe() -> None:
    assert slugify("Əmirbaj_Nurdəulet") == "əmirbaj_nurdəulet"
    assert slugify("Gor'kov  Nader") == "gor_kov_nader"


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setenv("DIPLOMA_ROOT", str(tmp_path))
    monkeypatch.setenv("DIPLOMA_DATA_DIR", str(raw))

    settings = load_settings()

    assert settings.root == tmp_path.resolve()
    assert settings.dataset_dir == raw.resolve()
    assert settings.manifests_dir == (tmp_path / "data/manifests").resolve()


def _write_silence(path: Path, seconds: float = 0.25, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * int(seconds * sample_rate))


def test_build_inventory_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "DATASET"
    _write_silence(data_dir / "Ivanov_Ivan.MOV.wav")
    _write_silence(data_dir / "Ivanov_Ivan_2.MOV.wav")

    records, summary = build_inventory(
        data_dir,
        tmp_path / "data/manifests",
        tmp_path / "reports",
        root=tmp_path,
    )

    assert len(records) == 2
    assert summary["n_files"] == 2
    assert summary["n_speakers"] == 1
    assert summary["take_counts"] == {2: 1}
    assert {record.take for record in records} == {None, 2}
    assert {record.speaker_id for record in records} == {"ivanov_ivan"}
    assert (tmp_path / "data/manifests/human_raw.csv").exists()
    assert (tmp_path / "reports/dataset_inventory.md").exists()
