"""Runtime device and ONNX Runtime execution-provider selection.

The same image can run on CPU, CUDA or ROCm. ``DIPLOMA_DEVICE`` selects the
preferred path; unavailable accelerators fall back to CPU instead of failing.

On ROCm, MIGraphX is preferred over the raw ROCM provider: it produces stable
results on RDNA3 consumer cards (gfx1101) where the MIOpen path can miscompute.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def requested_device() -> str:
    return os.environ.get("DIPLOMA_DEVICE", "auto").strip().lower()


def torch_device(requested: str | None = None) -> str:
    """Return a PyTorch device string, falling back to CPU.

    PyTorch exposes ROCm through the ``cuda`` API, so ``rocm`` maps to ``cuda``.
    """
    value = (requested or requested_device()).strip().lower()
    if value in {"", "cpu"}:
        return "cpu"
    try:
        import torch
    except Exception:
        return "cpu"
    if value in {"auto", "cuda", "gpu", "rocm", "hip", "amd"}:
        try:
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "cpu"


def asr_device() -> str:
    """Device for faster-whisper / CTranslate2.

    CTranslate2 only accelerates on CUDA. On ROCm the dashboard keeps ASR on
    CPU while the detector and content encoder use the GPU.
    """
    value = os.environ.get("DIPLOMA_ASR_DEVICE") or requested_device()
    value = value.strip().lower()
    if value in {"cuda", "gpu"}:
        return "cuda"
    if value in {"auto", ""}:
        try:
            import ctranslate2

            return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            return "cpu"
    return "cpu"


def _has_nvidia() -> bool:
    return Path("/dev/nvidia0").exists()


def _has_rocm() -> bool:
    return Path("/dev/kfd").exists()


def _usable_provider(name: str) -> bool:
    if name == "CUDAExecutionProvider":
        return _has_nvidia()
    if name in {"MIGraphXExecutionProvider", "ROCMExecutionProvider"}:
        return _has_rocm()
    return True


def _provider_entry(name: str, cache_key: str | None = None) -> Any:
    if name != "MIGraphXExecutionProvider" or not cache_key:
        return name
    cache = os.environ.get("DIPLOMA_ORT_CACHE", "").strip()
    if not cache:
        return name
    directory = Path(cache) / cache_key
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return name
    return (name, {"migraphx_model_cache_dir": str(directory)})


def onnx_providers(
    requested: str | None = None, cache_key: str | None = None
) -> list[Any]:
    """Return preferred ONNX Runtime providers, always ending in CPU.

    ``cache_key`` isolates MIGraphX caches by model and input shape. MIGraphX
    caches one compiled graph per key, so callers that can vary their input
    shape must not share a cache directory.
    """
    import onnxruntime as ort

    value = (requested or requested_device()).strip().lower()
    available = set(ort.get_available_providers())

    if value in {"auto", ""}:
        candidates = [
            name
            for name in (
                "CUDAExecutionProvider",
                "MIGraphXExecutionProvider",
                "ROCMExecutionProvider",
            )
            if name in available and _usable_provider(name)
        ][:1]
    elif value in {"cuda", "gpu"}:
        candidates = ["CUDAExecutionProvider"] if _has_nvidia() else []
    elif value in {"rocm", "hip", "amd"}:
        candidates = (
            ["MIGraphXExecutionProvider", "ROCMExecutionProvider"]
            if _has_rocm()
            else []
        )
    else:
        candidates = []

    providers = [
        _provider_entry(name, cache_key)
        for name in candidates
        if name in available
    ]
    if "CPUExecutionProvider" not in [
        item if isinstance(item, str) else item[0] for item in providers
    ]:
        providers.append("CPUExecutionProvider")
    return providers


__all__ = ["asr_device", "onnx_providers", "requested_device", "torch_device"]
