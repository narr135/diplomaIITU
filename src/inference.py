"""Offline spoof predictor used by the CLI and the dashboard.

Two backends are supported:

* a joblib bundle (scikit-learn scorer over eGeMAPS or WavLM embeddings),
* a self-contained ONNX graph (WavLM + pooling + scaler + linear head), which
  is preferred automatically when ``<bundle>.onnx`` and its metadata exist.

Both return the same result dictionary, so the UI does not care which one runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.preprocess.segment import (
    DEFAULT_HOP_S,
    DEFAULT_WINDOW_S,
    segment_speech,
)
from src.preprocess.vad import detect_speech

SAMPLE_RATE = 16000
MIN_CHUNK_S = 0.1


def _window_spans(values: np.ndarray) -> list[tuple[float, float]]:
    regions = detect_speech(values, SAMPLE_RATE)
    segments = segment_speech(values, SAMPLE_RATE, regions)
    if segments:
        return [(segment.start_s, segment.end_s) for segment in segments]

    duration = values.size / SAMPLE_RATE
    if duration <= DEFAULT_WINDOW_S:
        return [(0.0, duration)]
    return [
        (float(start), float(start + DEFAULT_WINDOW_S))
        for start in np.arange(0.0, duration - DEFAULT_WINDOW_S + 1e-9, DEFAULT_HOP_S)
    ]


def _probability(
    score: float,
    threshold: float,
    scale: float,
    calibration: dict[str, float] | None,
) -> float:
    from scipy.special import expit

    if calibration:
        return float(
            expit(float(calibration["a"]) * score + float(calibration["b"]))
        )
    return float(expit((score - threshold) / max(scale, 1e-6)))


def _predict(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold: float,
    scale: float,
    feature: str,
    score_chunk,
    calibration: dict[str, float] | None = None,
) -> dict[str, object]:
    from src.analysis.acoustic import input_quality
    from src.preprocess.normalize import resample_audio

    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate != SAMPLE_RATE:
        values = resample_audio(values, sample_rate, SAMPLE_RATE)

    rows: list[dict[str, object]] = []
    scores: list[float] = []
    minimum = int(MIN_CHUNK_S * SAMPLE_RATE)
    for start, end in _window_spans(values):
        low = max(0, int(round(start * SAMPLE_RATE)))
        high = min(values.size, int(round(end * SAMPLE_RATE)))
        chunk = values[low:high]
        if chunk.size < minimum:
            continue
        score = float(score_chunk(chunk))
        probability = _probability(score, threshold, scale, calibration)
        scores.append(score)
        rows.append(
            {
                "start": round(float(start), 2),
                "end": round(float(end), 2),
                "score": round(score, 4),
                "probability": round(probability, 4),
            }
        )

    quality = input_quality(values, SAMPLE_RATE)
    if not scores:
        return {
            "probability": None,
            "decision": "unknown",
            "score": None,
            "threshold": round(float(threshold), 4),
            "n_windows": 0,
            "per_window": [],
            "quality": quality,
            "feature": feature,
        }

    mean_score = float(np.mean(scores))
    mean_probability = _probability(mean_score, threshold, scale, calibration)
    return {
        "probability": round(mean_probability, 4),
        "decision": "spoof" if mean_score >= threshold else "bonafide",
        "score": round(mean_score, 4),
        "threshold": round(float(threshold), 4),
        "n_windows": len(rows),
        "per_window": rows,
        "quality": quality,
        "feature": feature,
    }


@dataclass
class SpoofPredictor:
    feature: str
    scorer: object
    threshold: float
    scale: float = 1.0
    model_name: str | None = None
    calibration: dict[str, float] | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    _wavlm_cache: object | None = field(default=None, init=False, repr=False)

    def _features(self, chunk: np.ndarray) -> np.ndarray:
        if self.feature == "egemaps":
            from src.features.egemaps import extract_egemaps_from_signal

            return extract_egemaps_from_signal(chunk, SAMPLE_RATE).reshape(1, -1)
        if self.feature == "wavlm":
            from src.features.wavlm import embed_chunks, load_model

            if self._wavlm_cache is None:
                self._wavlm_cache = load_model(
                    self.model_name or "microsoft/wavlm-base-plus", "cpu"
                )
            model, extractor = self._wavlm_cache
            return embed_chunks([chunk], model, extractor, device="cpu", batch_size=1)
        raise ValueError(f"unknown feature: {self.feature}")

    def _score_chunk(self, chunk: np.ndarray) -> float:
        return float(np.asarray(self.scorer.score(self._features(chunk))).reshape(-1)[0])

    def predict_waveform(
        self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE
    ) -> dict[str, object]:
        return _predict(
            samples,
            sample_rate,
            threshold=self.threshold,
            scale=self.scale,
            feature=self.feature,
            score_chunk=self._score_chunk,
            calibration=self.calibration,
        )


@dataclass
class OnnxSpoofPredictor:
    session: object
    input_name: str
    threshold: float
    scale: float = 1.0
    feature: str = "wavlm-onnx"
    calibration: dict[str, float] | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    model_path: str | None = None
    _cpu_session: object | None = field(default=None, init=False, repr=False)

    def _cpu_session_or_create(self, reason: str | None = None) -> object:
        if self._cpu_session is None:
            import onnxruntime as ort

            if reason:
                print(f"[onnx] {reason}; using CPU", flush=True)
            self._cpu_session = ort.InferenceSession(
                self.model_path, providers=["CPUExecutionProvider"]  # type: ignore[arg-type]
            )
        return self._cpu_session

    def _score_chunk(self, chunk: np.ndarray) -> float:
        values = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        feed = {self.input_name: values}
        session = self.session
        providers = getattr(session, "get_providers", lambda: [])()
        if (
            providers[:1] == ["MIGraphXExecutionProvider"]
            and self.model_path is not None
            and values.shape[1] != int(DEFAULT_WINDOW_S * SAMPLE_RATE)
        ):
            # MIGraphX recompiles for every new input shape. Short edge chunks
            # are rare, so run those on CPU instead of building a new graph.
            session = self._cpu_session_or_create()
        try:
            output = session.run(None, feed)[0]  # type: ignore[attr-defined]
        except Exception as error:
            if self.model_path is None:
                raise
            session = self._cpu_session_or_create(
                f"GPU inference failed ({error})"
            )
            output = session.run(None, feed)[0]  # type: ignore[attr-defined]
        return float(np.asarray(output).reshape(-1)[0])

    def predict_waveform(
        self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE
    ) -> dict[str, object]:
        return _predict(
            samples,
            sample_rate,
            threshold=self.threshold,
            scale=self.scale,
            feature=self.feature,
            score_chunk=self._score_chunk,
            calibration=self.calibration,
        )


def save_predictor(path: Path, predictor: SpoofPredictor) -> Path:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "feature": predictor.feature,
            "scorer": predictor.scorer,
            "threshold": predictor.threshold,
            "scale": predictor.scale,
            "model_name": predictor.model_name,
            "calibration": predictor.calibration,
            "metadata": predictor.metadata,
        },
        path,
    )
    return path


def load_onnx_predictor(onnx_path: Path, metadata_path: Path) -> OnnxSpoofPredictor:
    import json

    import onnxruntime as ort

    from src.runtime import onnx_providers

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    providers = onnx_providers(cache_key="detector-4s-v1")
    try:
        session = ort.InferenceSession(str(onnx_path), providers=providers)
    except Exception:
        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
    return OnnxSpoofPredictor(
        session=session,
        input_name=session.get_inputs()[0].name,
        threshold=float(metadata["threshold"]),
        scale=float(metadata.get("scale", 1.0)),
        feature=str(metadata.get("feature", "wavlm-onnx")),
        calibration=metadata.get("calibration"),
        metadata=metadata,
        model_path=str(onnx_path),
    )


def load_predictor(path: Path) -> SpoofPredictor | OnnxSpoofPredictor:
    path = Path(path)
    if path.suffix == ".onnx":
        return load_onnx_predictor(path, path.with_suffix(".onnx.json"))

    onnx_path = path.with_suffix(".onnx")
    metadata_path = onnx_path.with_suffix(".onnx.json")
    if onnx_path.exists() and metadata_path.exists():
        return load_onnx_predictor(onnx_path, metadata_path)

    import joblib

    payload = joblib.load(path)
    return SpoofPredictor(
        feature=str(payload["feature"]),
        scorer=payload["scorer"],
        threshold=float(payload["threshold"]),
        scale=float(payload.get("scale", 1.0)),
        model_name=payload.get("model_name"),
        calibration=payload.get("calibration"),
        metadata=payload.get("metadata", {}),
    )


__all__ = [
    "SAMPLE_RATE",
    "OnnxSpoofPredictor",
    "SpoofPredictor",
    "load_onnx_predictor",
    "load_predictor",
    "save_predictor",
]
