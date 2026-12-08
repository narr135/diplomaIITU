#!/usr/bin/env python3
"""Generate Piper spoof segments from the students' own transcripts.

This is *slice A*: a deliberately easy, channel-confounded negative set used to
exercise the evaluation harness end-to-end before matched clones exist. Each
Piper voice is assigned to one speaker-disjoint fold, so no voice can leak
across a train/test boundary.

Outputs::

    data/synthetic/piper/<voice>/<recording_id>.wav
    data/manifests/segments_piper.csv

Usage::

    python3 -m scripts.make_piper_spoof --download
    python3 -m scripts.make_piper_spoof --recordings-per-voice 12
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.audio import read_audio
from src.config import load_settings
from src.preprocess.channel import channel_match, load_noise_bank, noise_for_fold
from src.preprocess.normalize import DEFAULT_HIGHPASS_HZ, highpass, rms_normalize
from src.preprocess.segment import (
    DEFAULT_HOP_S,
    DEFAULT_MIN_SPEECH_RATIO,
    DEFAULT_WINDOW_S,
    segment_speech,
)
from src.preprocess.vad import detect_speech

DEFAULT_VOICES = [
    "en_US-amy-low",
    "en_US-danny-low",
    "en_US-kathleen-low",
    "en_US-lessac-low",
    "en_GB-alan-low",
]
DEFAULT_FOLDS = 5
DEFAULT_SEED = 1337
TARGET_SR = 16000
MAX_CHUNK_CHARS = 320

FIELDS = [
    "segment_id",
    "recording_id",
    "path",
    "speaker_id",
    "group_id",
    "generator",
    "label",
    "split",
    "fold",
    "channel",
    "start_s",
    "end_s",
    "duration_s",
    "speech_ratio",
    "rms_dbfs",
    "consent",
]


@dataclass(frozen=True)
class VoiceJob:
    voice: str
    model_path: str
    speaker_id: str
    fold: int
    items: tuple[tuple[str, str, str], ...]  # (source recording id, text, output path)
    noise_bank_path: str | None = None


def voice_key(voice: str) -> str:
    return voice.replace("-", "_").lower()


def assign_voice_folds(voices: list[str], folds: int) -> dict[str, int]:
    return {voice: index % folds for index, voice in enumerate(sorted(voices))}


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        if len(" ".join(current)) >= max_chars:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


def _voice_module():
    try:
        import piper_tts as piper
    except ImportError:  # pragma: no cover - older piper releases
        import piper
    return piper


def synthesize(voice, text: str, target_sr: int = TARGET_SR) -> np.ndarray:
    piper = _voice_module()
    config = piper.SynthesisConfig(sentence_silence=0.15)
    pieces: list[np.ndarray] = []
    sample_rate = target_sr
    for chunk in chunk_text(text):
        for audio in voice.synthesize(chunk, syn_config=config):
            pieces.append(np.asarray(audio.audio_float_array, dtype=np.float32))
            sample_rate = int(audio.sample_rate)
    if not pieces:
        return np.zeros(0, dtype=np.float32)

    wave = np.concatenate(pieces)
    if sample_rate != target_sr:
        import soxr

        wave = np.asarray(soxr.resample(wave, sample_rate, target_sr), dtype=np.float32)
    return wave.astype(np.float32)


def _run_voice(job: VoiceJob, *, root: Path, force: bool) -> list[dict[str, object]]:
    import soundfile as sf

    piper = _voice_module()
    voice = piper.PiperVoice.load(job.model_path)
    noise_bank = (
        load_noise_bank(Path(job.noise_bank_path)) if job.noise_bank_path else None
    )
    noise = noise_for_fold(noise_bank, job.fold) if noise_bank is not None else None
    channel = "matched" if noise_bank is not None else "clean"
    rows: list[dict[str, object]] = []

    for source_id, text, output_path in job.items:
        output = Path(output_path)
        if force or not output.exists():
            wave = synthesize(voice, text)
            if wave.size == 0:
                continue
            wave = highpass(wave, TARGET_SR, DEFAULT_HIGHPASS_HZ)
            wave, _ = rms_normalize(wave, TARGET_SR)
            if noise is not None:
                seed = zlib.crc32(f"{job.speaker_id}|{source_id}|matched".encode())
                wave = channel_match(
                    wave,
                    TARGET_SR,
                    noise_bank=noise,
                    rng=np.random.default_rng(seed),
                )
                wave, _ = rms_normalize(wave, TARGET_SR)
            output.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output), wave, TARGET_SR, subtype="PCM_16")

        samples, sample_rate = read_audio(output)
        mono = samples[:, 0]
        regions = detect_speech(mono, sample_rate)
        segments = segment_speech(
            mono,
            sample_rate,
            regions,
            window_s=DEFAULT_WINDOW_S,
            hop_s=DEFAULT_HOP_S,
            min_speech_ratio=DEFAULT_MIN_SPEECH_RATIO,
        )
        recording_id = f"{job.speaker_id}__{source_id}"
        try:
            relative = str(output.relative_to(root))
        except ValueError:
            relative = str(output)
        for segment in segments:
            rows.append(
                {
                    "segment_id": (
                        f"{recording_id}_{int(round(segment.start_s * 1000)):07d}"
                    ),
                    "recording_id": recording_id,
                    "path": relative,
                    "speaker_id": job.speaker_id,
                    "group_id": job.speaker_id,
                    "generator": "piper",
                    "label": 1,
                    "split": "cv",
                    "fold": job.fold,
                    "channel": channel,
                    "start_s": round(segment.start_s, 3),
                    "end_s": round(segment.end_s, 3),
                    "duration_s": round(segment.duration_s, 3),
                    "speech_ratio": round(segment.speech_ratio, 4),
                    "rms_dbfs": round(segment.rms_dbfs, 2),
                    "consent": True,
                }
            )
    return rows


def _load_recordings(manifests_dir: Path) -> list[tuple[str, str, int]]:
    """Return ``(recording_id, text, fold)`` for CV recordings with English text."""
    transcripts: dict[str, str] = {}
    with (manifests_dir / "transcripts.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("language") == "en" and (row.get("text") or "").strip():
                transcripts[row["recording_id"]] = row["text"].strip()

    recordings: list[tuple[str, str, int]] = []
    with (manifests_dir / "human.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "exclude" or int(row.get("fold", -1)) < 0:
                continue
            text = transcripts.get(row["recording_id"])
            if text:
                recordings.append((row["recording_id"], text, int(row["fold"])))
    return recordings


def _download(missing: list[str], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "piper.download_voices",
            *missing,
            "--download-dir",
            str(directory),
        ],
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", nargs="+", default=DEFAULT_VOICES)
    parser.add_argument("--recordings-per-voice", type=int, default=12)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--condition",
        choices=["clean", "matched"],
        default="clean",
        help="clean PCM or AAC+noise channel-matched audio",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="fetch missing voices")
    parser.add_argument("--force", action="store_true", help="re-synthesise existing WAVs")
    args = parser.parse_args(argv)

    noise_bank_path = None
    if args.condition == "matched":
        bank = settings.data_dir / "channel" / "noise_bank.npz"
        if not bank.exists():
            print(f"missing noise bank: {bank}; run scripts.build_noise_bank")
            return 1
        noise_bank_path = str(bank)
        output_root = settings.synthetic_dir / "piper_matched"
        default_output = settings.manifests_dir / "segments_piper_matched.csv"
    else:
        output_root = settings.synthetic_dir / "piper"
        default_output = settings.manifests_dir / "segments_piper.csv"
    output = args.output or default_output

    voices_dir = settings.synthetic_dir / "piper" / "voices"
    models = {voice: voices_dir / f"{voice}.onnx" for voice in args.voices}
    missing = [voice for voice, path in models.items() if not path.exists()]
    if missing:
        if not args.download:
            print(f"missing voices: {missing}; rerun with --download")
            return 1
        _download(missing, voices_dir)

    recordings = _load_recordings(settings.manifests_dir)
    if not recordings:
        print("no CV recordings with English transcripts found")
        return 1

    rng = random.Random(args.seed)
    pool = sorted(recordings)
    selected = rng.sample(pool, min(args.recordings_per_voice, len(pool)))
    folds = assign_voice_folds(args.voices, args.folds)

    jobs: list[VoiceJob] = []
    for voice in args.voices:
        speaker_id = f"piper_{voice_key(voice)}"
        items = tuple(
            (
                recording_id,
                text,
                str(output_root / voice_key(voice) / f"{recording_id}.wav"),
            )
            for recording_id, text, _ in selected
        )
        jobs.append(
            VoiceJob(
                voice=voice,
                model_path=str(models[voice]),
                speaker_id=speaker_id,
                fold=folds[voice],
                items=items,
                noise_bank_path=noise_bank_path,
            )
        )

    from concurrent.futures import ProcessPoolExecutor

    rows: list[dict[str, object]] = []
    if args.workers == 1 or len(jobs) == 1:
        for job in jobs:
            rows.extend(_run_voice(job, root=settings.root, force=args.force))
    else:
        workers = args.workers or min(len(jobs), 8)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_run_voice, job, root=settings.root, force=args.force)
                for job in jobs
            ]
            for future in futures:
                rows.extend(future.result())

    rows.sort(key=lambda row: str(row["segment_id"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "voices": len(args.voices),
        "recordings_per_voice": len(selected),
        "segments": len(rows),
        "condition": args.condition,
        "folds": folds,
        "output": str(output),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
