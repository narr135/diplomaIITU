"""Frozen WavLM embeddings for the detector head.

One vector per segment: mean and standard deviation of the last hidden layer,
pooled over the non-padded frames. The encoder is frozen; only a linear /
logistic head is trained, which keeps the model small and exportable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = "microsoft/wavlm-base-plus"
SAMPLE_RATE = 16000
FEATURE_PREFIX = "wavlm"
DEFAULT_BATCH_SIZE = 8


def model_dependencies():
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel

    return torch, Wav2Vec2FeatureExtractor, WavLMModel


def load_model(model_name: str = DEFAULT_MODEL, device: str = "cpu"):
    torch, feature_extractor_cls, model_cls = model_dependencies()
    threads = int(os.environ.get("DIPLOMA_TORCH_THREADS", "0")) or max(
        1, (os.cpu_count() or 4) // 2
    )
    torch.set_num_threads(max(1, threads))
    extractor = feature_extractor_cls.from_pretrained(model_name)
    model = model_cls.from_pretrained(model_name)
    model.to(torch.device(device))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, extractor


def feature_names(hidden_size: int, prefix: str = FEATURE_PREFIX) -> list[str]:
    return [f"{prefix}_{index:04d}" for index in range(2 * hidden_size)]


def pool_hidden(hidden, lengths):
    """Mean + std pooling over valid frames.

    ``hidden`` is ``(batch, frames, dim)`` and ``lengths`` is ``(batch,)``.
    """
    import torch

    lengths = lengths.to(hidden.device)
    positions = torch.arange(hidden.size(1), device=hidden.device)[None, :]
    mask = (positions < lengths[:, None]).unsqueeze(-1).to(hidden.dtype)
    total = mask.sum(dim=1).clamp_min(1.0)
    mean = (hidden * mask).sum(dim=1) / total
    variance = (hidden.square() * mask).sum(dim=1) / total - mean.square()
    std = variance.clamp_min(1e-6).sqrt()
    return torch.cat([mean, std], dim=1)


def _output_lengths(model, input_lengths):
    for candidate in (model, getattr(model, "wavlm", None)):
        method = getattr(candidate, "_get_feat_extract_output_lengths", None)
        if method is not None:
            return method(input_lengths)
    return (input_lengths - 400) // 320 + 1


def embed_chunks(chunks: list[np.ndarray], model, extractor, *, device: str, batch_size: int) -> np.ndarray:
    import torch

    hidden_size = int(model.config.hidden_size)
    if not chunks:
        return np.zeros((0, 2 * hidden_size), dtype=np.float32)

    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(chunks), batch_size):
            batch = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks[start : start + batch_size]]
            inputs = extractor(
                batch,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            )
            input_values = inputs["input_values"].to(device)
            attention = inputs["attention_mask"].to(device)
            output = model(
                input_values=input_values,
                attention_mask=attention,
                output_hidden_states=True,
            )
            lengths = _output_lengths(model, attention.sum(dim=-1))
            pooled = pool_hidden(output.hidden_states[-1], lengths)
            rows.append(pooled.cpu().numpy().astype(np.float32))
    return np.concatenate(rows, axis=0)


@dataclass(frozen=True)
class SegmentSpec:
    segment_id: str
    start_s: float
    end_s: float


def group_specs(manifest) -> dict[str, list[SegmentSpec]]:
    groups: dict[str, list[SegmentSpec]] = {}
    for row in manifest.itertuples(index=False):
        groups.setdefault(str(row.path), []).append(
            SegmentSpec(
                segment_id=str(row.segment_id),
                start_s=float(row.start_s),
                end_s=float(row.end_s),
            )
        )
    return groups


def _chunks_from_file(path: Path, specs: list[SegmentSpec]) -> list[np.ndarray]:
    import soundfile as sf

    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples[:, 0]
    if sample_rate != SAMPLE_RATE:
        from src.preprocess.normalize import resample_audio

        mono = resample_audio(mono, sample_rate, SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    for spec in specs:
        low = max(0, int(round(spec.start_s * SAMPLE_RATE)))
        high = min(mono.size, int(round(spec.end_s * SAMPLE_RATE)))
        chunks.append(mono[low:high] if high > low else np.zeros(SAMPLE_RATE, dtype=np.float32))
    return chunks


def extract_wavlm(
    manifest,
    output: Path,
    *,
    root: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    device: str = "cpu",
    batch_size: int = DEFAULT_BATCH_SIZE,
    limit: int | None = None,
) -> pd.DataFrame:
    groups = group_specs(manifest)
    if not groups:
        raise ValueError("manifest has no segments")

    model, extractor = load_model(model_name, device=device)
    hidden_size = int(model.config.hidden_size)
    rows: dict[str, np.ndarray] = {}

    for path, specs in groups.items():
        if limit is not None and len(rows) >= limit:
            break
        resolved = Path(path)
        if root is not None and not resolved.is_absolute():
            resolved = Path(root) / resolved
        chunks = _chunks_from_file(resolved, specs)
        if limit is not None:
            chunks = chunks[: max(0, limit - len(rows))]
            specs = specs[: len(chunks)]
        embeddings = embed_chunks(
            chunks, model, extractor, device=device, batch_size=batch_size
        )
        for spec, vector in zip(specs, embeddings, strict=True):
            rows[spec.segment_id] = vector

    frame = pd.DataFrame(
        [rows[segment_id] for segment_id in rows],
        columns=feature_names(hidden_size),
        dtype=np.float32,
    )
    frame.insert(0, "segment_id", list(rows))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return frame


__all__ = [
    "DEFAULT_MODEL",
    "embed_chunks",
    "extract_wavlm",
    "feature_names",
    "load_model",
    "pool_hidden",
]
