"""Model registry, export, validated import and activation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import onnx
import soundfile as sf
from onnx import TensorProto, helper

from src.dashboard import models


def _tiny_onnx(path: Path, input_name: str = "input_values", output_name: str = "score") -> None:
    inputs = [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, ["batch", "samples"])]
    outputs = [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["batch", "one"])]
    node = helper.make_node("ReduceMean", [input_name], [output_name], axes=[1], keepdims=1)
    graph = helper.make_graph([node], "tiny", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _metadata(path: Path, **overrides: object) -> None:
    payload = {
        "feature": "wavlm-onnx",
        "threshold": 0.0,
        "scale": 1.0,
        "sample_rate": 16000,
        "model": "tiny",
        "generated_at": "2026-01-01T00:00:00+00:00",
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _tone(path: Path, seconds: float = 2.0) -> None:
    sample_rate = 16000
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32), sample_rate)


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    root.mkdir()
    onnx_path = root / "spoof_bundle.onnx"
    _tiny_onnx(onnx_path)
    _metadata(root / "spoof_bundle.onnx.json")
    (root / "fluency_bundle.joblib").write_bytes(b"fake")
    return root


def test_export_bundle_contents(tmp_path: Path) -> None:
    root = _root(tmp_path)

    archive = models.export_bundle(root, tmp_path / "bundle.zip", root / "spoof_bundle.onnx")

    names = set(zipfile.ZipFile(archive).namelist())
    assert names == {
        "spoof_bundle.onnx",
        "spoof_bundle.onnx.json",
        "fluency_bundle.joblib",
        "model_card.json",
    }


def test_import_activate_delete(tmp_path: Path) -> None:
    root = _root(tmp_path)
    archive = models.export_bundle(root, tmp_path / "bundle.zip", root / "spoof_bundle.onnx")
    tone = tmp_path / "tone.wav"
    _tone(tone)

    entry, report = models.import_model(root, [archive], name="tiny-import", smoke_paths=[tone])

    assert report["ok"], report["errors"]
    assert entry is not None
    assert entry.name == "tiny-import"
    assert "tiny-import" in [item.name for item in models.list_models(root)]

    models.set_default_model(root, Path(entry.path))
    assert models.default_model_path(root) == Path(entry.path).resolve()

    assert models.delete_model(root, "tiny-import")
    assert models.default_model_path(root) == (root / "spoof_bundle.onnx").resolve()


def test_invalid_input_name_is_rejected(tmp_path: Path) -> None:
    onnx_path = tmp_path / "bad.onnx"
    _tiny_onnx(onnx_path, input_name="audio")
    meta = tmp_path / "bad.onnx.json"
    _metadata(meta)
    tone = tmp_path / "tone.wav"
    _tone(tone)

    report = models.validate_model(onnx_path, meta, smoke_paths=[tone])

    assert not report["ok"]
    assert any("input_values" in error for error in report["errors"])


def test_zip_traversal_is_rejected(tmp_path: Path) -> None:
    root = _root(tmp_path)
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../evil.onnx", b"not a model")

    entry, report = models.import_model(root, [archive])

    assert entry is None
    assert not report["ok"]
