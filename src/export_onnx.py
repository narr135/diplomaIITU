"""Export the final WavLM + linear bundle to a self-contained ONNX graph.

The graph includes waveform normalisation, the frozen encoder, mean+std
pooling, the StandardScaler and the logistic head, so a single ONNX Runtime
session reproduces the dashboard score on CPU.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.features.wavlm import DEFAULT_MODEL, embed_chunks

SAMPLE_RATE = 16000
OPSET = 17
EPS = 1e-7


class WavlmSpoofWrapper:
    """Factory for the torch module (kept importable without transformers)."""

    @staticmethod
    def build(encoder, scaler_mean, scaler_scale, coef, intercept, normalize: bool = False):
        import torch

        class _Wrapper(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = encoder
                self.normalize = normalize
                self.register_buffer("scaler_mean", torch.as_tensor(scaler_mean, dtype=torch.float32))
                self.register_buffer("scaler_scale", torch.as_tensor(scaler_scale, dtype=torch.float32))
                self.register_buffer("coef", torch.as_tensor(coef, dtype=torch.float32))
                self.register_buffer("intercept", torch.as_tensor(intercept, dtype=torch.float32))

            def forward(self, input_values):
                values = input_values.to(torch.float32)
                if self.normalize:
                    mean_in = values.mean(dim=-1, keepdim=True)
                    var_in = values.var(dim=-1, keepdim=True, unbiased=False)
                    values = (values - mean_in) / torch.sqrt(var_in + EPS)
                hidden = self.encoder(
                    input_values=values, output_hidden_states=True
                ).hidden_states[-1]
                pooled = torch.cat(
                    [hidden.mean(dim=1), hidden.std(dim=1, unbiased=False)], dim=1
                )
                scaled = (pooled - self.scaler_mean) / self.scaler_scale
                return scaled @ self.coef.t() + self.intercept

        return _Wrapper()


def _load_encoder(model_name: str = DEFAULT_MODEL):
    from transformers import WavLMModel

    try:
        encoder = WavLMModel.from_pretrained(model_name, attn_implementation="eager")
    except (TypeError, ValueError):
        encoder = WavLMModel.from_pretrained(model_name)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def _chunks(manifest_path: Path, limit: int = 3) -> list[np.ndarray]:
    import pandas as pd
    import soundfile as sf

    from src.preprocess.normalize import resample_audio

    frame = pd.read_csv(manifest_path).head(limit)
    chunks: list[np.ndarray] = []
    for row in frame.itertuples(index=False):
        samples, rate = sf.read(str(row.path), dtype="float32", always_2d=True)
        mono = samples[:, 0]
        if rate != SAMPLE_RATE:
            mono = resample_audio(mono, rate, SAMPLE_RATE)
        low = max(0, int(round(float(row.start_s) * SAMPLE_RATE)))
        high = min(mono.size, int(round(float(row.end_s) * SAMPLE_RATE)))
        if high - low > SAMPLE_RATE // 10:
            chunks.append(mono[low:high].astype(np.float32))
    return chunks


def export_bundle(
    bundle_path: Path,
    output_path: Path,
    *,
    manifest_path: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    parity_chunks: int = 3,
) -> dict[str, object]:
    import joblib
    import onnx
    import onnxruntime as ort
    import torch
    from transformers import Wav2Vec2FeatureExtractor

    payload = joblib.load(bundle_path)
    pipeline = payload["scorer"].model_
    scaler = pipeline.named_steps["standardscaler"]
    classifier = pipeline.named_steps["logisticregression"]
    encoder = _load_encoder(model_name)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)

    wrapper = WavlmSpoofWrapper.build(
        encoder,
        scaler.mean_,
        scaler.scale_,
        classifier.coef_,
        classifier.intercept_,
        normalize=bool(extractor.do_normalize),
    ).eval()

    dummy = torch.zeros(1, SAMPLE_RATE * 4, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(output_path),
        input_names=["input_values"],
        output_names=["score"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "samples"},
            "score": {0: "batch"},
        },
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(output_path))

    session = ort.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    differences: list[float] = []
    if manifest_path is not None and manifest_path.exists():
        for chunk in _chunks(manifest_path, parity_chunks):
            reference_features = embed_chunks(
                [chunk], encoder, extractor, device="cpu", batch_size=1
            )
            reference = float(payload["scorer"].score(reference_features)[0])
            onnx_score = float(
                session.run(
                    None, {input_name: chunk.reshape(1, -1).astype(np.float32)}
                )[0][0][0]
            )
            differences.append(abs(reference - onnx_score))

    metadata = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model_name,
        "feature": "wavlm-onnx",
        "sample_rate": SAMPLE_RATE,
        "threshold": float(payload["threshold"]),
        "scale": float(payload.get("scale", 1.0)),
        "calibration": payload.get("calibration"),
        "n_segments": payload.get("metadata", {}).get("n_segments"),
        "opset": OPSET,
        "bytes": int(output_path.stat().st_size),
        "parity_max_abs": round(max(differences), 6) if differences else None,
        "parity_chunks": len(differences),
    }
    import json

    output_path.with_suffix(".onnx.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


__all__ = ["WavlmSpoofWrapper", "export_bundle"]
