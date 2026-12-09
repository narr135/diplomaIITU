"""Pipeline that turns one recording into acoustic + speech + rubric output."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from src.analysis.acoustic import analyze_acoustic, voice_stability
from src.analysis.content import assess_content
from src.analysis.rubric import evaluate, load_rubric
from src.analysis.speech import analyze_speech, highlight_transcript
from src.asr import transcribe_recording
from src.audio import read_audio
from src.preprocess.normalize import (
    DEFAULT_HIGHPASS_HZ,
    choose_channel,
    highpass,
    resample_audio,
    rms_normalize,
)

TARGET_SR = 16000


def _read_with_fallback(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV/FLAC directly, fall back to ffmpeg for browser formats."""
    try:
        return read_audio(path)
    except Exception:
        ffmpeg = "ffmpeg"
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(path), "-ac", "1",
                 "-ar", str(TARGET_SR), str(temporary)],
                check=True,
            )
            return read_audio(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def load_audio(path: str | Path) -> np.ndarray:
    """Decode, select the active channel, resample to 16 kHz, normalise."""
    samples, sample_rate = _read_with_fallback(Path(path))
    mono, _ = choose_channel(samples)
    mono = resample_audio(mono, sample_rate, TARGET_SR)
    mono = highpass(mono, TARGET_SR, DEFAULT_HIGHPASS_HZ)
    mono, _ = rms_normalize(mono, TARGET_SR)
    return np.asarray(mono, dtype=np.float32)


def analyze_response(
    audio_path: str | Path,
    asr_model,
    *,
    vowel: dict[str, object] | None = None,
    config: dict | None = None,
    fluency_model=None,
    model_answer: str | None = None,
    key_terms: str | list[str] | None = None,
    content_config: dict | None = None,
    text_encoder=None,
) -> dict[str, object]:
    samples = load_audio(audio_path)
    acoustic = analyze_acoustic(samples, TARGET_SR)
    transcription = transcribe_recording(asr_model, samples)
    speech = analyze_speech(
        transcription["words"], float(transcription["duration_s"])  # type: ignore[arg-type]
    )
    duration = round(float(len(samples) / TARGET_SR), 2)
    rubric = config or load_rubric()

    fluency_prediction = None
    fluency_level = None
    fluency_gated = False
    if fluency_model is not None:
        fluency_prediction = fluency_model.predict_analysis(acoustic, speech, duration)
        gate = float(rubric.get("fluency", {}).get("model_gate", 0.55))
        if float(fluency_prediction.get("probability", 0.0)) >= gate:
            fluency_level = fluency_prediction.get("level")
        else:
            fluency_gated = True

    content = None
    if model_answer and str(model_answer).strip():
        content = assess_content(
            str(transcription["text"]),
            str(model_answer),
            key_terms,
            config=content_config,
            encoder=text_encoder,
        )

    evaluation = evaluate(
        acoustic,
        speech,
        vowel=vowel,
        config=rubric,
        fluency_level=fluency_level,
        content=content,
        fluency_gated=fluency_gated,
    )
    return {
        "duration_s": duration,
        "acoustic": acoustic,
        "asr": {
            "language": transcription["language"],
            "language_probability": transcription["language_probability"],
            "text": transcription["text"],
            "n_words": transcription["n_words"],
        },
        "speech": {**speech, "highlighted": highlight_transcript(speech)},
        "fluency": fluency_prediction,
        "fluency_gated": fluency_gated,
        "content": content,
        "evaluation": evaluation,
    }


def analyze_vowel(audio_path: str | Path) -> dict[str, object]:
    samples = load_audio(audio_path)
    metrics = voice_stability(samples, TARGET_SR)
    acoustic = analyze_acoustic(samples, TARGET_SR)
    return {
        "duration_s": round(float(len(samples) / TARGET_SR), 2),
        "stability": metrics,
        "pitch": acoustic["pitch"],
        "quality": acoustic["quality"],
    }


__all__ = ["TARGET_SR", "analyze_response", "analyze_vowel", "load_audio"]
