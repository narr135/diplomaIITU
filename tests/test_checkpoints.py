from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from src.checkpoints import format_results, verify_checkpoints


def _lock(tmp_path: Path, path: Path, size: int, digest: str, required: bool = True) -> Path:
    payload = {
        "version": 1,
        "checkpoints": [
            {
                "name": "unit-test",
                "kind": "local",
                "path": str(path.relative_to(tmp_path)),
                "sha256": digest,
                "size": size,
                "required": required,
            }
        ],
    }
    lock = tmp_path / "checkpoints.lock"
    lock.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return lock


def test_checkpoint_ok(tmp_path: Path) -> None:
    target = tmp_path / "model.bin"
    target.write_bytes(b"pinned payload")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    lock = _lock(tmp_path, target, target.stat().st_size, digest)
    results = verify_checkpoints(lock, root=tmp_path, cache_root=tmp_path)
    assert results[0].status == "ok"
    assert "0 failed" in format_results(results)


def test_checkpoint_hash_mismatch(tmp_path: Path) -> None:
    target = tmp_path / "model.bin"
    target.write_bytes(b"changed payload")
    lock = _lock(tmp_path, target, target.stat().st_size, "0" * 64)
    results = verify_checkpoints(lock, root=tmp_path, cache_root=tmp_path)
    assert results[0].status == "hash_mismatch"


def test_checkpoint_missing_optional(tmp_path: Path) -> None:
    lock = _lock(tmp_path, tmp_path / "absent.bin", 1, "0" * 64, required=False)
    results = verify_checkpoints(lock, root=tmp_path, cache_root=tmp_path)
    assert results[0].status == "missing"
    assert "not available" in format_results(results)
