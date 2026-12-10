"""Device and ONNX Runtime provider selection with CPU fallbacks."""

from __future__ import annotations

import onnxruntime as ort

from src.runtime import asr_device, onnx_providers, torch_device


def test_cpu_providers(monkeypatch) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "cpu")
    assert onnx_providers() == ["CPUExecutionProvider"]


def test_rocm_prefers_migraphx(monkeypatch) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "rocm")
    monkeypatch.delenv("DIPLOMA_ORT_CACHE", raising=False)
    monkeypatch.setattr("src.runtime._has_rocm", lambda: True)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["ROCMExecutionProvider", "MIGraphXExecutionProvider", "CPUExecutionProvider"],
    )
    assert onnx_providers() == [
        "MIGraphXExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_rocm_without_provider_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "rocm")
    monkeypatch.setattr("src.runtime._has_rocm", lambda: True)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert onnx_providers() == ["CPUExecutionProvider"]


def test_cuda_without_device_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "cuda")
    monkeypatch.setattr("src.runtime._has_nvidia", lambda: False)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert onnx_providers() == ["CPUExecutionProvider"]


def test_rocm_cache_key_isolated(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "rocm")
    monkeypatch.setenv("DIPLOMA_ORT_CACHE", str(tmp_path))
    monkeypatch.setattr("src.runtime._has_rocm", lambda: True)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["MIGraphXExecutionProvider", "CPUExecutionProvider"],
    )
    providers = onnx_providers(cache_key="detector-4s-v1")
    assert providers[0][0] == "MIGraphXExecutionProvider"
    assert providers[0][1]["migraphx_model_cache_dir"] == str(
        tmp_path / "detector-4s-v1"
    )
    assert (tmp_path / "detector-4s-v1").is_dir()


def test_asr_uses_cpu_on_rocm(monkeypatch) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "rocm")
    monkeypatch.delenv("DIPLOMA_ASR_DEVICE", raising=False)
    assert asr_device() == "cpu"


def test_torch_rocm_is_cuda_api(monkeypatch) -> None:
    monkeypatch.setenv("DIPLOMA_DEVICE", "rocm")

    class _Torch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    assert torch_device() == "cuda"
