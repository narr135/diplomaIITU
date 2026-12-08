"""Audio normalisation, VAD, segmentation and transcription."""

from src.preprocess.normalize import normalize_file
from src.preprocess.segment import segment_speech
from src.preprocess.vad import detect_speech

__all__ = ["detect_speech", "normalize_file", "segment_speech"]
