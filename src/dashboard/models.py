"""Model registry, validated ONNX import and bundle export for the dashboard."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

FORMAT_VERSION = 1
REQUIRED_META = ("feature", "threshold", "scale", "sample_rate")
SUPPORTED_OPSETS = (13, 21)
MAX_ONNX_BYTES = 1_500_000_000
MAX_EXTRACT_BYTES = 2_000_000_000
EXPORT_NAME = "diploma_model_bundle.zip"


@dataclass(frozen=True)
class ModelEntry:
    name: str
    path: str
    metadata_path: str
    source: str
    size: int
    created: str
    is_default: bool

    def as_row(self) -> dict[str, object]:
        return {
            "Name": self.name,
            "Source": self.source,
            "Size MB": round(self.size / 1_000_000, 1),
            "Created": self.created,
            "Default": "yes" if self.is_default else "",
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (slug[:48] or "model")


def builtin_onnx(models_root: Path) -> Path:
    return models_root / "spoof_bundle.onnx"


def builtin_meta(models_root: Path) -> Path:
    return models_root / "spoof_bundle.onnx.json"


def pointer_path(models_root: Path) -> Path:
    return models_root / "active_model.json"


def imported_root(models_root: Path) -> Path:
    return models_root / "imported"


def _pointer_data(models_root: Path) -> dict:
    path = pointer_path(models_root)
    if not path.exists():
        return {}
    try:
        return _read_json(path)
    except (json.JSONDecodeError, OSError):
        return {}


def _is_default(models_root: Path, onnx: Path) -> bool:
    pointer = _pointer_data(models_root)
    relative = pointer.get("path")
    if not relative:
        return False
    try:
        return (models_root / relative).resolve() == onnx.resolve()
    except OSError:
        return False


def _entry(models_root: Path, name: str, onnx: Path, meta: Path, source: str) -> ModelEntry:
    try:
        metadata = _read_json(meta)
    except (json.JSONDecodeError, OSError):
        metadata = {}
    created = str(metadata.get("generated_at") or datetime.fromtimestamp(onnx.stat().st_mtime))
    return ModelEntry(
        name=name,
        path=str(onnx.resolve()),
        metadata_path=str(meta.resolve()),
        source=source,
        size=onnx.stat().st_size,
        created=created,
        is_default=_is_default(models_root, onnx),
    )


def list_models(models_root: Path) -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    if builtin_onnx(models_root).exists() and builtin_meta(models_root).exists():
        entries.append(
            _entry(models_root, "Built-in", builtin_onnx(models_root), builtin_meta(models_root), "builtin")
        )
    for onnx in sorted(imported_root(models_root).glob("*/spoof_bundle.onnx")):
        meta = onnx.with_suffix(".onnx.json")
        if meta.exists():
            entries.append(_entry(models_root, onnx.parent.name, onnx, meta, "imported"))
    return entries


def default_model_path(models_root: Path, *, verify_hash: bool = True) -> Path:
    pointer = _pointer_data(models_root)
    relative = pointer.get("path")
    if relative:
        candidate = (models_root / relative).resolve()
        if candidate.exists() and candidate.suffix == ".onnx":
            expected = pointer.get("sha256")
            if not verify_hash or not expected or sha256(candidate) == expected:
                return candidate
    if builtin_onnx(models_root).exists():
        return builtin_onnx(models_root).resolve()
    return (models_root / "spoof_bundle.joblib").resolve()


def set_default_model(models_root: Path, model_path: Path) -> dict:
    model_path = Path(model_path).resolve()
    if not model_path.exists() or model_path.suffix != ".onnx":
        raise FileNotFoundError(model_path)
    try:
        relative = model_path.relative_to(models_root.resolve())
    except ValueError as error:
        raise ValueError("model must live under the models directory") from error
    payload = {
        "path": str(relative),
        "sha256": sha256(model_path),
        "set_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    pointer_path(models_root).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def delete_model(models_root: Path, name: str) -> bool:
    target = (imported_root(models_root) / name).resolve()
    if imported_root(models_root).resolve() not in target.parents:
        return False
    if not target.exists():
        return False
    pointer = _pointer_data(models_root)
    relative = pointer.get("path", "")
    if relative.startswith(f"imported/{name}/"):
        pointer_path(models_root).unlink(missing_ok=True)
    shutil.rmtree(target)
    return True


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_bundle(models_root: Path, destination: Path, model_path: Path | None = None) -> Path:
    onnx = Path(model_path).resolve() if model_path else default_model_path(models_root)
    if not onnx.exists() or onnx.suffix != ".onnx":
        raise FileNotFoundError(f"no ONNX model to export: {onnx}")
    meta = onnx.with_suffix(".onnx.json")
    if not meta.exists():
        raise FileNotFoundError(meta)

    metadata = _read_json(meta)
    fluency = models_root / "fluency_bundle.joblib"
    files = {"spoof_bundle.onnx": onnx, "spoof_bundle.onnx.json": meta}
    if fluency.exists():
        files["fluency_bundle.joblib"] = fluency
    card = {
        "format_version": FORMAT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": metadata.get("model"),
        "feature": metadata.get("feature"),
        "sample_rate": metadata.get("sample_rate"),
        "threshold": metadata.get("threshold"),
        "scale": metadata.get("scale"),
        "opset": metadata.get("opset"),
        "n_segments": metadata.get("n_segments"),
        "files": {
            name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for name, path in files.items()
        },
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    card_path = destination.with_suffix(".card.json")
    _write_json(card_path, card)

    with zipfile.ZipFile(destination, "w") as archive:
        archive.write(onnx, "spoof_bundle.onnx", compress_type=zipfile.ZIP_STORED)
        archive.write(meta, "spoof_bundle.onnx.json", compress_type=zipfile.ZIP_DEFLATED)
        if fluency.exists():
            archive.write(fluency, "fluency_bundle.joblib", compress_type=zipfile.ZIP_DEFLATED)
        archive.write(card_path, "model_card.json", compress_type=zipfile.ZIP_DEFLATED)
    card_path.unlink(missing_ok=True)
    return destination


def _safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        total = 0
        for info in archive.infolist():
            parts = Path(info.filename).parts
            if info.filename.startswith("/") or ".." in parts:
                raise ValueError(f"unsafe zip member: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"symlink in zip: {info.filename}")
            total += info.file_size
            if total > MAX_EXTRACT_BYTES:
                raise ValueError("archive is too large")
        archive.extractall(destination)


def _find_upload(uploads: list[Path], workdir: Path) -> tuple[Path, Path]:
    sources: list[Path] = []
    for upload in uploads:
        upload = Path(upload)
        if upload.suffix.lower() == ".zip":
            _safe_extract(upload, workdir / "unzipped")
        else:
            shutil.copy2(upload, workdir / upload.name)
    for path in workdir.rglob("*"):
        if path.is_file():
            sources.append(path)

    onnx_files = [path for path in sources if path.suffix.lower() == ".onnx"]
    if len(onnx_files) != 1:
        raise ValueError("archive must contain exactly one .onnx model")
    onnx = onnx_files[0]

    candidates = [
        onnx.with_name(onnx.name + ".json"),
        onnx.with_suffix(".onnx.json"),
        onnx.with_suffix(".json"),
    ]
    meta = next((path for path in candidates if path.exists()), None)
    if meta is None:
        for path in onnx.parent.glob("*.json"):
            try:
                if all(key in _read_json(path) for key in REQUIRED_META):
                    meta = path
                    break
            except (json.JSONDecodeError, OSError):
                continue
    if meta is None:
        raise ValueError("missing ONNX metadata JSON (threshold, scale, sample_rate, feature)")
    return onnx, meta


def validate_model(
    onnx_path: Path,
    meta_path: Path,
    *,
    smoke_paths: list[Path] | None = None,
) -> dict[str, object]:
    import onnx

    from src.analysis.pipeline import load_audio
    from src.inference import load_onnx_predictor

    errors: list[str] = []
    warnings: list[str] = []
    metadata: dict = {}
    smoke: list[dict[str, object]] = []

    try:
        metadata = _read_json(meta_path)
    except (json.JSONDecodeError, OSError) as error:
        errors.append(f"metadata is not valid JSON: {error}")

    for key in REQUIRED_META:
        if key not in metadata:
            errors.append(f"metadata is missing `{key}`")
    if metadata.get("sample_rate") not in (None, 16000):
        errors.append("metadata sample_rate must be 16000")

    size = onnx_path.stat().st_size if onnx_path.exists() else 0
    if size == 0:
        errors.append("ONNX file is missing or empty")
    elif size > MAX_ONNX_BYTES:
        errors.append("ONNX file is larger than 1.5 GB")

    try:
        graph = onnx.load(str(onnx_path))
        onnx.checker.check_model(graph)
    except Exception as error:  # noqa: BLE001 - surfaced to the UI
        errors.append(f"ONNX checker failed: {error}")
        graph = None

    if graph is not None:
        opsets = [item.version for item in graph.opset_import]
        if opsets and max(opsets) > SUPPORTED_OPSETS[1]:
            errors.append(f"opset {max(opsets)} is newer than supported ({SUPPORTED_OPSETS[1]})")
        elif opsets and max(opsets) < SUPPORTED_OPSETS[0]:
            warnings.append(f"opset {max(opsets)} is older than expected")
        inputs = [item.name for item in graph.graph.input]
        outputs = [item.name for item in graph.graph.output]
        if "input_values" not in inputs:
            errors.append(f"graph must expose `input_values` (found {inputs})")
        if "score" not in outputs:
            errors.append(f"graph must expose `score` (found {outputs})")

    predictor = None
    if not errors:
        try:
            predictor = load_onnx_predictor(onnx_path, meta_path)
        except Exception as error:  # noqa: BLE001
            errors.append(f"ONNX Runtime failed to load the model: {error}")

    if predictor is not None:
        if smoke_paths is None:
            from src.config import load_settings

            dashboard = load_settings().data_dir / "dashboard"
            smoke_paths = [dashboard / "smoke_human.wav", dashboard / "smoke_clone.wav"]
            if not any(path.exists() for path in smoke_paths):
                import tempfile

                import numpy as np
                import soundfile as sf

                tone = Path(tempfile.mkdtemp(prefix="smoke-")) / "tone.wav"
                sample_rate = 16000
                time = np.arange(sample_rate * 2) / sample_rate
                sf.write(
                    str(tone),
                    (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32),
                    sample_rate,
                )
                smoke_paths = [tone]
                warnings.append(
                    "smoke clips unavailable; used a synthetic tone for a structural check"
                )
        for index, path in enumerate(smoke_paths):
            if not path.exists():
                warnings.append(f"smoke clip missing: {path.name}")
                continue
            try:
                result = predictor.predict_waveform(load_audio(path))
            except Exception as error:  # noqa: BLE001
                errors.append(f"smoke test failed on {path.name}: {error}")
                continue
            probability = result.get("probability")
            if probability is None or not isinstance(probability, (int, float)):
                errors.append(f"smoke test returned no finite score on {path.name}")
                continue
            smoke.append(
                {
                    "clip": path.name,
                    "decision": result["decision"],
                    "probability": round(float(probability), 4),
                }
            )
            expected = "bonafide" if index == 0 else "spoof"
            if index < 2 and result["decision"] != expected:
                warnings.append(
                    f"{path.name}: expected {expected}, got {result['decision']} "
                    f"(p={float(probability):.2f})"
                )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "metadata": metadata,
        "smoke": smoke,
        "size": size,
        "sha256": sha256(onnx_path) if onnx_path.exists() else "",
    }


def import_model(
    models_root: Path,
    uploads: list[Path],
    *,
    name: str | None = None,
    smoke_paths: list[Path] | None = None,
) -> tuple[ModelEntry | None, dict[str, object]]:
    models_root = Path(models_root)
    with tempfile.TemporaryDirectory(prefix="model-import-") as directory:
        workdir = Path(directory)
        try:
            onnx_path, meta_path = _find_upload(uploads, workdir)
        except (ValueError, OSError, zipfile.BadZipFile) as error:
            return None, {
                "ok": False,
                "errors": [str(error)],
                "warnings": [],
                "metadata": {},
                "smoke": [],
                "size": 0,
                "sha256": "",
            }

        report = validate_model(onnx_path, meta_path, smoke_paths=smoke_paths)
        if not report["ok"]:
            return None, report

        metadata = report.get("metadata", {})
        slug = slugify(name or str(metadata.get("model") or onnx_path.stem))
        destination = imported_root(models_root) / slug
        suffix = 2
        while destination.exists():
            destination = imported_root(models_root) / f"{slug}-{suffix}"
            suffix += 1
        destination.mkdir(parents=True)
        shutil.copy2(onnx_path, destination / "spoof_bundle.onnx")
        shutil.copy2(meta_path, destination / "spoof_bundle.onnx.json")
        _write_json(
            destination / "model_card.json",
            {
                "format_version": FORMAT_VERSION,
                "imported_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": "upload",
                "validation": {
                    "size": report["size"],
                    "sha256": report["sha256"],
                    "warnings": report["warnings"],
                    "smoke": report["smoke"],
                },
                "metadata": metadata,
            },
        )
        entry = _entry(
            models_root,
            destination.name,
            destination / "spoof_bundle.onnx",
            destination / "spoof_bundle.onnx.json",
            "imported",
        )
        return entry, report


def registry_rows(models_root: Path) -> list[dict[str, object]]:
    return [entry.as_row() for entry in list_models(models_root)]


def model_choices(models_root: Path) -> list[str]:
    return [entry.name for entry in list_models(models_root)]


__all__ = [
    "EXPORT_NAME",
    "FORMAT_VERSION",
    "ModelEntry",
    "builtin_meta",
    "builtin_onnx",
    "default_model_path",
    "delete_model",
    "export_bundle",
    "import_model",
    "list_models",
    "model_choices",
    "registry_rows",
    "set_default_model",
    "sha256",
    "slugify",
    "validate_model",
]
