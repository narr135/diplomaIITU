"""Verify pinned pretrained checkpoints against ``configs/checkpoints.lock``.

The lock file pins Hugging Face revisions and SHA-256 hashes for the encoder,
ASR, embedding, and synthetic-generation assets. Verification is intentionally
read-only: it never downloads, moves, or rewrites a checkpoint.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_LOCK = Path("configs/checkpoints.lock")


@dataclass(frozen=True)
class CheckpointEntry:
    name: str
    kind: str
    sha256: str
    size: int
    required: bool = True
    repo_id: str | None = None
    revision: str | None = None
    file: str | None = None
    path: str | None = None


@dataclass(frozen=True)
class CheckpointResult:
    name: str
    kind: str
    path: Path
    expected_sha256: str
    actual_sha256: str | None
    expected_size: int
    actual_size: int | None
    status: str
    required: bool


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def default_cache_root() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def load_lock(path: Path | str = DEFAULT_LOCK) -> list[CheckpointEntry]:
    import yaml

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = payload.get("checkpoints")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must contain a non-empty 'checkpoints' list")
    entries: list[CheckpointEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError(f"checkpoint entry must be a mapping, got {type(item)!r}")
        entries.append(
            CheckpointEntry(
                name=str(item["name"]),
                kind=str(item["kind"]),
                sha256=str(item["sha256"]),
                size=int(item["size"]),
                required=bool(item.get("required", True)),
                repo_id=str(item["repo_id"]) if item.get("repo_id") else None,
                revision=str(item["revision"]) if item.get("revision") else None,
                file=str(item["file"]) if item.get("file") else None,
                path=str(item["path"]) if item.get("path") else None,
            )
        )
    return entries


def resolve_path(
    entry: CheckpointEntry,
    *,
    root: Path,
    cache_root: Path,
) -> Path:
    if entry.kind == "huggingface":
        if not entry.repo_id or not entry.revision or not entry.file:
            raise ValueError(f"incomplete Hugging Face entry: {entry.name}")
        folder = "models--" + entry.repo_id.replace("/", "--")
        return cache_root / folder / "snapshots" / entry.revision / entry.file
    if entry.kind == "local":
        if not entry.path:
            raise ValueError(f"incomplete local entry: {entry.name}")
        return root / entry.path
    raise ValueError(f"unknown checkpoint kind: {entry.kind}")


def verify_checkpoints(
    lock_path: Path | str = DEFAULT_LOCK,
    *,
    root: Path | str | None = None,
    cache_root: Path | str | None = None,
    verify_hash: bool = True,
) -> list[CheckpointResult]:
    project_root = Path(root).expanduser().resolve() if root else Path.cwd()
    hub = Path(cache_root).expanduser() if cache_root else default_cache_root()
    results: list[CheckpointResult] = []
    for entry in load_lock(lock_path):
        path = resolve_path(entry, root=project_root, cache_root=hub)
        actual_size: int | None = None
        actual_hash: str | None = None
        status = "ok"
        if not path.exists():
            status = "missing"
        else:
            actual_size = path.stat().st_size
            if actual_size != entry.size:
                status = "size_mismatch"
            elif verify_hash:
                actual_hash = sha256_file(path)
                if actual_hash != entry.sha256:
                    status = "hash_mismatch"
        results.append(
            CheckpointResult(
                name=entry.name,
                kind=entry.kind,
                path=path,
                expected_sha256=entry.sha256,
                actual_sha256=actual_hash,
                expected_size=entry.size,
                actual_size=actual_size,
                status=status,
                required=entry.required,
            )
        )
    return results


def format_results(results: list[CheckpointResult]) -> str:
    lines = [
        f"{'CHECKPOINT':28} {'KIND':12} {'STATUS':14} {'SIZE':>12}  PATH",
        "-" * 110,
    ]
    for item in results:
        size = "missing" if item.actual_size is None else f"{item.actual_size:,}"
        lines.append(
            f"{item.name:28} {item.kind:12} {item.status:14} {size:>12}  {item.path}"
        )
    required_total = sum(item.required for item in results)
    optional_total = len(results) - required_total
    required_failures = [
        item for item in results if item.required and item.status != "ok"
    ]
    optional_failures = [
        item for item in results if not item.required and item.status != "ok"
    ]
    lines.append("")
    lines.append(
        f"required: {required_total} checked, {len(required_failures)} failed"
    )
    if optional_total:
        lines.append(
            f"optional/generation-only: {optional_total} checked, "
            f"{len(optional_failures)} not available"
        )
    return "\n".join(lines)


def summary(results: list[CheckpointResult]) -> dict[str, Any]:
    return {
        "total": len(results),
        "ok": sum(item.status == "ok" for item in results),
        "failed_required": sum(
            item.required and item.status != "ok" for item in results
        ),
        "missing_optional": sum(
            not item.required and item.status != "ok" for item in results
        ),
    }


__all__ = [
    "CheckpointEntry",
    "CheckpointResult",
    "DEFAULT_LOCK",
    "default_cache_root",
    "format_results",
    "load_lock",
    "resolve_path",
    "sha256_file",
    "summary",
    "verify_checkpoints",
]
