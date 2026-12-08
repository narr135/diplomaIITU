#!/usr/bin/env python3
"""Generate XTTS-v2 clones of students, optionally channel-matched.

Each cloned segment inherits the *source speaker's* ``group_id`` and fold, so a
clone can never sit on the opposite side of a speaker-disjoint split from the
student it imitates. Text comes from the student's own transcript, so content is
matched between the bonafide and cloned classes.

Two conditions can be produced from one synthesis pass:

``clean``
    high-passed, level-normalised 16 kHz PCM (the raw synthesis domain).

``matched``
    the clean signal passed through an AAC round-trip and mixed with room tone
    from *other folds*, then re-normalised. This removes the trivial
    "clean TTS vs. phone recording" channel shortcut.

Outputs::

    data/synthetic/xtts/references/<speaker_id>.wav
    data/synthetic/xtts/<speaker_id>/clone__<recording_id>.wav         # clean
    data/synthetic/xtts_matched/<speaker_id>/clone__<recording_id>.wav # matched
    data/manifests/segments_xtts_clean.csv
    data/manifests/segments_xtts_matched.csv

Usage::

    python3 -m scripts.make_xtts_spoof --speakers 1 --max-chars 300   # smoke test
    python3 -m scripts.make_xtts_spoof --speakers all --condition both
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.audio import read_audio
from src.config import load_settings
from src.preprocess.channel import channel_match, load_noise_bank, noise_for_fold
from src.preprocess.normalize import (
    DEFAULT_HIGHPASS_HZ,
    DEFAULT_TARGET_DBFS,
    highpass,
    rms_normalize,
)
from src.preprocess.segment import (
    DEFAULT_HOP_S,
    DEFAULT_MIN_SPEECH_RATIO,
    DEFAULT_WINDOW_S,
    segment_speech,
)
from src.preprocess.vad import detect_speech, frame_energy_db

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
TARGET_SR = 16000
REFERENCE_S = 15.0
CONDITIONS = ("clean", "matched")
MAX_CHUNK_CHARS = 200
CHUNK_SILENCE_S = 0.08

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


def patch_torchaudio_load() -> None:
    """Route ``torchaudio.load`` through soundfile.

    This ROCm torchaudio build delegates ``load`` to torchcodec, whose wheel is
    ABI-incompatible with the ROCm torch build. XTTS only ever loads local WAV
    files, so a soundfile shim with the same ``(channels, frames), sr``
    contract is sufficient.
    """
    import soundfile as sf
    import torch
    import torchaudio

    def load(path, **_kwargs):
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sample_rate

    torchaudio.load = load


@dataclass(frozen=True)
class Source:
    speaker_id: str
    speaker_raw: str
    fold: int
    recording_id: str
    processed_path: str
    text: str


def _seed(source: Source, condition: str) -> int:
    digest = hashlib.sha256(f"{source.speaker_id}|{condition}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def truncate_text(text: str, max_chars: int) -> str:
    """Cut at a sentence boundary near ``max_chars`` rather than mid-word."""
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    for marker in (". ", "? ", "! "):
        index = window.rfind(marker)
        if index >= int(0.6 * max_chars):
            return window[: index + 1]
    index = window.rfind(" ")
    return window[:index] if index > 0 else window


def first_speech_offset(
    samples: np.ndarray, sample_rate: int, threshold_db: float = -40.0
) -> float:
    db = frame_energy_db(samples, sample_rate)
    active = np.flatnonzero(db > threshold_db)
    if active.size == 0:
        return 0.0
    return float(active[0] * 0.01)


def make_reference(
    source: Path, destination: Path, sample_rate: int = TARGET_SR, seconds: float = REFERENCE_S
) -> Path:
    samples, input_sr = read_audio(source)
    mono = samples[:, 0]
    if input_sr != sample_rate:
        import soxr

        mono = np.asarray(soxr.resample(mono, input_sr, sample_rate), dtype=np.float32)
    start = int(first_speech_offset(mono, sample_rate) * sample_rate)
    clip = mono[start : start + int(seconds * sample_rate)]
    destination.parent.mkdir(parents=True, exist_ok=True)

    import soundfile as sf

    sf.write(str(destination), clip, sample_rate, subtype="PCM_16")
    return destination


def select_sources(
    manifests_dir: Path,
    *,
    speakers: int | None,
    max_chars: int,
    root: Path,
) -> list[Source]:
    texts: dict[str, str] = {}
    with (manifests_dir / "transcripts.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("language") == "en" and (row.get("text") or "").strip():
                texts[row["recording_id"]] = row["text"].strip()

    recordings: list[dict[str, str]] = []
    with (manifests_dir / "human.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "exclude" or int(row.get("fold", -1)) < 0:
                continue
            if row["recording_id"] in texts:
                recordings.append(row)

    def best_per_key(rows: list[dict[str, str]], key) -> list[dict[str, str]]:
        chosen: dict[str, dict[str, str]] = {}
        for row in rows:
            group = key(row)
            current = chosen.get(group)
            if current is None or len(texts[row["recording_id"]]) > len(
                texts[current["recording_id"]]
            ):
                chosen[group] = row
        return list(chosen.values())

    if speakers is None:
        candidates = best_per_key(recordings, key=lambda row: row["speaker_id"])
        candidates.sort(key=lambda row: (int(row["fold"]), row["speaker_id"]))
    else:
        by_fold: dict[int, list[dict[str, str]]] = {}
        for row in recordings:
            by_fold.setdefault(int(row["fold"]), []).append(row)
        candidates = []
        for fold in sorted(by_fold)[:speakers]:
            longest = max(
                by_fold[fold],
                key=lambda row: float(row.get("duration_s") or 0.0),
            )
            candidates.append(longest)

    selected: list[Source] = []
    for chosen in candidates:
        text = truncate_text(texts[chosen["recording_id"]], max_chars)
        processed = (
            Path("data/processed/16k")
            / chosen["speaker_id"]
            / f"{chosen['recording_id']}.wav"
        )
        selected.append(
            Source(
                speaker_id=chosen["speaker_id"],
                speaker_raw=chosen.get("speaker_raw", ""),
                fold=int(chosen["fold"]),
                recording_id=chosen["recording_id"],
                processed_path=str(root / processed),
                text=text,
            )
        )
    return selected


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split at word boundaries so each chunk stays under XTTS's token limit."""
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


def synthesise(tts, text: str, reference: Path) -> np.ndarray:
    """Synthesise long text with the speaker latents computed once.

    XTTS asserts on texts above ~400 tokens and its internal sentence splitter
    fails on unpunctuated ASR output, so we chunk manually and call the model's
    ``inference`` with precomputed conditioning latents.
    """
    model = getattr(tts.synthesizer, "tts_model", None)
    chunks = chunk_text(text)
    if model is not None and hasattr(model, "get_conditioning_latents"):
        try:
            latents = model.get_conditioning_latents(audio_path=str(reference))
            sample_rate = int(tts.synthesizer.output_sample_rate)
            silence = np.zeros(int(CHUNK_SILENCE_S * sample_rate), dtype=np.float32)
            pieces: list[np.ndarray] = []
            for chunk in chunks:
                output = model.inference(
                    chunk,
                    "en",
                    latents[0],
                    latents[1],
                    enable_text_splitting=False,
                )
                if isinstance(output, dict):
                    audio = np.asarray(output["wav"], dtype=np.float32).reshape(-1)
                else:
                    audio = output.squeeze(0).detach().cpu().numpy().astype(np.float32)
                pieces.append(audio)
                pieces.append(silence)
            return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        except Exception as error:  # pragma: no cover - fallback for model changes
            print(f"latent synthesis failed ({error}); falling back to tts()", flush=True)

    audio = tts.tts(
        text=text,
        speaker_wav=str(reference),
        language="en",
        split_sentences=True,
    )
    return np.asarray(audio, dtype=np.float32)


def prepare_clean(wave: np.ndarray, input_sample_rate: int) -> np.ndarray:
    if input_sample_rate != TARGET_SR:
        import soxr

        wave = np.asarray(soxr.resample(wave, input_sample_rate, TARGET_SR), dtype=np.float32)
    wave = highpass(wave, TARGET_SR, DEFAULT_HIGHPASS_HZ)
    wave, _ = rms_normalize(wave, TARGET_SR)
    return wave.astype(np.float32)


def condition_audio(
    clean: np.ndarray,
    condition: str,
    *,
    source: Source,
    noise_bank: dict[str, np.ndarray] | None,
) -> np.ndarray:
    if condition == "clean":
        return clean
    if condition != "matched":
        raise ValueError(f"unknown condition: {condition}")
    noise = noise_for_fold(noise_bank, source.fold) if noise_bank is not None else None
    degraded = channel_match(
        clean,
        TARGET_SR,
        noise_bank=noise,
        rng=np.random.default_rng(_seed(source, condition)),
    )
    degraded, _ = rms_normalize(degraded, TARGET_SR, target_dbfs=DEFAULT_TARGET_DBFS)
    return degraded.astype(np.float32)


def _paths(synthetic_dir: Path, source: Source) -> dict[str, Path]:
    stem = f"clone__{source.recording_id}.wav"
    return {
        "clean": synthetic_dir / "xtts" / source.speaker_id / stem,
        "matched": synthetic_dir / "xtts_matched" / source.speaker_id / stem,
    }


def segment_file(
    source: Source,
    path: Path,
    root: Path,
    *,
    condition: str,
) -> list[dict[str, object]]:
    import soundfile as sf

    samples, sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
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

    recording_id = f"clone_{source.speaker_id}__{source.recording_id}"
    try:
        relative = str(path.relative_to(root))
    except ValueError:
        relative = str(path)

    rows: list[dict[str, object]] = []
    for segment in segments:
        rows.append(
            {
                "segment_id": (
                    f"{recording_id}_{condition}_{int(round(segment.start_s * 1000)):07d}"
                ),
                "recording_id": recording_id,
                "path": relative,
                "speaker_id": f"clone_{source.speaker_id}",
                "group_id": source.speaker_id,
                "generator": "xtts_v2",
                "label": 1,
                "split": "cv",
                "fold": source.fold,
                "channel": condition,
                "start_s": round(segment.start_s, 3),
                "end_s": round(segment.end_s, 3),
                "duration_s": round(segment.duration_s, 3),
                "speech_ratio": round(segment.speech_ratio, 4),
                "rms_dbfs": round(segment.rms_dbfs, 2),
                "consent": True,
            }
        )
    return rows


def write_manifest(rows: list[dict[str, object]], path: Path) -> None:
    rows = sorted(rows, key=lambda row: str(row["segment_id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def manifest_paths(base: Path, conditions: tuple[str, ...]) -> dict[str, Path]:
    if len(conditions) == 1:
        return {conditions[0]: base}
    stem, suffix = base.stem, base.suffix or ".csv"
    return {
        condition: base.with_name(f"{stem}_{condition}{suffix}") for condition in conditions
    }


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    os.environ.setdefault("TTS_HOME", str(settings.synthetic_dir / "xtts" / "tts_home"))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--speakers",
        default="5",
        help="number of speakers to clone, one per fold, or 'all'",
    )
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument(
        "--condition",
        choices=["clean", "matched", "both"],
        default="both",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output", type=Path, default=settings.manifests_dir / "segments_xtts.csv"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    speakers = None if str(args.speakers).lower() == "all" else int(args.speakers)
    conditions = CONDITIONS if args.condition == "both" else (args.condition,)
    noise_bank = None
    if "matched" in conditions:
        bank_path = settings.data_dir / "channel" / "noise_bank.npz"
        if not bank_path.exists():
            print(f"missing noise bank: {bank_path}; run scripts.build_noise_bank")
            return 1
        noise_bank = load_noise_bank(bank_path)

    sources = select_sources(
        settings.manifests_dir,
        speakers=speakers,
        max_chars=args.max_chars,
        root=settings.root,
    )
    if not sources:
        print("no students with transcripts found")
        return 1

    paths = {
        source.speaker_id: _paths(settings.synthetic_dir, source) for source in sources
    }
    needs_synthesis = any(
        args.force or not paths[source.speaker_id][condition].exists()
        for source in sources
        for condition in conditions
    )

    tts = None
    output_sample_rate = TARGET_SR
    device = "none"
    if needs_synthesis:
        import torch
        from TTS.api import TTS

        patch_torchaudio_load()
        device = (
            "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        )
        if device == "auto":
            device = "cpu"
        print(f"device: {device}", flush=True)
        tts = TTS(model_name=MODEL_NAME, progress_bar=True).to(device)
        output_sample_rate = int(tts.synthesizer.output_sample_rate)

    rows_by_condition: dict[str, list[dict[str, object]]] = {
        condition: [] for condition in conditions
    }
    total = len(sources)
    for index, source in enumerate(sources, start=1):
        reference = make_reference(
            Path(source.processed_path),
            settings.synthetic_dir / "xtts" / "references" / f"{source.speaker_id}.wav",
        )
        files = paths[source.speaker_id]
        clean_wave = None

        for condition in conditions:
            destination = files[condition]
            if args.force or not destination.exists():
                if clean_wave is None:
                    if tts is None:
                        raise RuntimeError("synthesis required but TTS is not loaded")
                    raw = synthesise(tts, source.text, reference)
                    if raw.size == 0:
                        clean_wave = np.zeros(0, dtype=np.float32)
                    else:
                        clean_wave = prepare_clean(raw, output_sample_rate)
                if clean_wave.size == 0:
                    break
                wave = condition_audio(
                    clean_wave,
                    condition,
                    source=source,
                    noise_bank=noise_bank,
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                import soundfile as sf

                sf.write(str(destination), wave, TARGET_SR, subtype="PCM_16")

            rows_by_condition[condition].extend(
                segment_file(source, destination, settings.root, condition=condition)
            )

        print(
            f"[{index}/{total}] {source.speaker_id} fold={source.fold} "
            f"chars={len(source.text)}",
            flush=True,
        )

    targets = manifest_paths(args.output, conditions)
    summary: dict[str, object] = {
        "speakers": len(sources),
        "folds": {source.speaker_id: source.fold for source in sources},
        "max_chars": args.max_chars,
        "device": device,
        "manifests": {},
    }
    for condition in conditions:
        rows = rows_by_condition[condition]
        write_manifest(rows, targets[condition])
        summary["manifests"][condition] = {
            "segments": len(rows),
            "path": str(targets[condition]),
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
