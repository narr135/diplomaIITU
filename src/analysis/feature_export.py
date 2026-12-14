"""Segment-level feature tables and CSV/JSON export.

The dashboard already computes whole-response acoustic and speech summaries.
This module slices those summaries into the comparison units required by the
diploma protocol:

* the entire response;
* beginning / middle / end thirds;
* fixed 5, 10 and 20 second windows;
* windows immediately before and after prolonged pauses;
* individual answers, when question timing is supplied.

Optional eGeMAPS functionals are added only during export, because openSMILE is
a development-image dependency and is slower than the base features.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

PROLONGED_PAUSE_S = 1.0
PAUSE_CONTEXT_S = 3.0
WINDOW_SIZES = (5.0, 10.0, 20.0)
MIN_SEGMENT_S = 0.1
F0_ABRUPT_HZ = 30.0
ENERGY_ABRUPT_DB = 6.0

INCOMPLETE_ENDINGS = {
    "a", "an", "and", "are", "as", "at", "because", "but", "by", "for",
    "from", "he", "if", "in", "is", "it", "of", "on", "or", "so", "that",
    "the", "they", "to", "was", "we", "were", "when", "which", "while",
    "with", "you",
}


def parse_questions(value: str | list[dict[str, object]] | None) -> list[dict[str, object]]:
    """Parse question timing from ``id | start | end`` lines.

    ``start`` and ``end`` are seconds in the analysed recording. A line with
    only two values gets an automatic ``Q1``, ``Q2``, ... identifier.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return _normalise_questions(value)

    questions: list[dict[str, object]] = []
    for line_number, raw in enumerate(str(value).splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in re.split(r"[|,\t]", line) if part.strip()]
        if len(parts) == 2:
            identifier = f"Q{len(questions) + 1}"
            start, end = parts
        elif len(parts) == 3:
            identifier, start, end = parts
        else:
            raise ValueError(
                f"question line {line_number}: use 'id | start | end' or 'start | end'"
            )
        try:
            questions.append(
                {"id": identifier, "start_s": float(start), "end_s": float(end)}
            )
        except ValueError as error:
            raise ValueError(
                f"question line {line_number}: start and end must be numbers"
            ) from error
    return _normalise_questions(questions)


def _normalise_questions(
    questions: list[dict[str, object]],
) -> list[dict[str, object]]:
    normalised: list[dict[str, object]] = []
    for index, item in enumerate(questions, start=1):
        identifier = str(item.get("id") or f"Q{index}")
        try:
            start = float(item.get("start_s", item.get("start", 0.0)))
            end = float(item.get("end_s", item.get("end", 0.0)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"question {identifier}: invalid start/end") from error
        if end < start:
            start, end = end, start
        normalised.append({"id": identifier, "start_s": start, "end_s": end})
    normalised.sort(key=lambda item: float(item["start_s"]))
    return normalised


def _contour(acoustic: dict[str, object], name: str, value_key: str) -> tuple[np.ndarray, np.ndarray]:
    contour = acoustic.get(name, {}).get("contour", {}) if isinstance(acoustic.get(name), dict) else {}
    times = np.asarray(contour.get("times", []), dtype=np.float64).reshape(-1)
    raw = contour.get(value_key, [])
    values = np.asarray(
        [np.nan if value is None else float(value) for value in raw],
        dtype=np.float64,
    ).reshape(-1)
    if times.size != values.size:
        size = min(times.size, values.size)
        times, values = times[:size], values[:size]
    return times, values


def _window_values(
    times: np.ndarray, values: np.ndarray, start: float, end: float
) -> tuple[np.ndarray, np.ndarray]:
    if times.size == 0:
        return times, values
    mask = (times >= start) & (times <= end)
    return times[mask], values[mask]


def _slope(times: np.ndarray, values: np.ndarray) -> float | None:
    if values.size < 2:
        return None
    try:
        return round(float(np.polyfit(times, values, 1)[0]), 4)
    except (ValueError, np.linalg.LinAlgError):
        return None


def _extrema(values: np.ndarray) -> int:
    if values.size < 3:
        return 0
    signs = np.sign(np.diff(values))
    signs = signs[signs != 0]
    if signs.size < 2:
        return 0
    return int(np.sum(signs[1:] != signs[:-1]))


def _f0_metrics(acoustic: dict[str, object], start: float, end: float) -> dict[str, object]:
    times, values = _window_values(*_contour(acoustic, "pitch", "hz"), start, end)
    valid = np.isfinite(values) & (values > 0.0)
    result: dict[str, object] = {
        "f0_voiced_ratio": round(float(valid.mean()), 4) if values.size else 0.0,
        "f0_median_hz": None,
        "f0_mean_hz": None,
        "f0_std_hz": None,
        "f0_min_hz": None,
        "f0_max_hz": None,
        "f0_semitone_std": None,
        "f0_semitone_range": None,
        "f0_slope_hz_s": None,
        "f0_abs_change_hz": None,
        "f0_local_extrema": 0,
        "f0_abrupt_shifts": 0,
    }
    if valid.sum() < 5:
        return result

    voiced_times = times[valid]
    hz = values[valid]
    median = float(np.median(hz))
    semitones = 12.0 * np.log2(hz / median)
    result.update(
        {
            "f0_median_hz": round(median, 2),
            "f0_mean_hz": round(float(hz.mean()), 2),
            "f0_std_hz": round(float(hz.std()), 2),
            "f0_min_hz": round(float(hz.min()), 2),
            "f0_max_hz": round(float(hz.max()), 2),
            "f0_semitone_std": round(float(semitones.std()), 3),
            "f0_semitone_range": round(
                float(np.percentile(semitones, 95) - np.percentile(semitones, 5)), 3
            ),
            "f0_slope_hz_s": _slope(voiced_times, hz),
            "f0_abs_change_hz": round(float(abs(hz[-1] - hz[0])), 2),
            "f0_local_extrema": _extrema(hz),
            "f0_abrupt_shifts": int(np.sum(np.abs(np.diff(hz)) >= F0_ABRUPT_HZ)),
        }
    )
    return result


def _energy_metrics(acoustic: dict[str, object], start: float, end: float) -> dict[str, object]:
    times, values = _window_values(*_contour(acoustic, "energy", "db"), start, end)
    valid = np.isfinite(values)
    result: dict[str, object] = {
        "intensity_mean_db": None,
        "intensity_std_db": None,
        "intensity_min_db": None,
        "intensity_max_db": None,
        "intensity_p10_db": None,
        "intensity_p90_db": None,
        "intensity_range_db": None,
        "intensity_slope_db_s": None,
        "intensity_abs_change_db": None,
        "intensity_local_extrema": 0,
        "intensity_abrupt_shifts": 0,
    }
    if valid.sum() < 2:
        return result

    db = values[valid]
    result.update(
        {
            "intensity_mean_db": round(float(db.mean()), 2),
            "intensity_std_db": round(float(db.std()), 2),
            "intensity_min_db": round(float(db.min()), 2),
            "intensity_max_db": round(float(db.max()), 2),
            "intensity_p10_db": round(float(np.percentile(db, 10)), 2),
            "intensity_p90_db": round(float(np.percentile(db, 90)), 2),
            "intensity_range_db": round(
                float(np.percentile(db, 90) - np.percentile(db, 10)), 2
            ),
            "intensity_slope_db_s": _slope(times[valid], db),
            "intensity_abs_change_db": round(float(abs(db[-1] - db[0])), 2),
            "intensity_local_extrema": _extrema(db),
            "intensity_abrupt_shifts": int(
                np.sum(np.abs(np.diff(db)) >= ENERGY_ABRUPT_DB)
            ),
        }
    )
    return result


def _word_list(speech: dict[str, object]) -> list[dict[str, object]]:
    words: list[dict[str, object]] = []
    for item in speech.get("words", []):
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            words.append(
                {"word": str(item.get("word", "")), "start": start, "end": end}
            )
    words.sort(key=lambda item: float(item["start"]))
    return words


def _pause_events(speech: dict[str, object]) -> list[dict[str, float]]:
    pauses = speech.get("pauses", {}) if isinstance(speech.get("pauses"), dict) else {}
    events: list[dict[str, float]] = []
    for item in pauses.get("events", []):
        try:
            start = float(item["start"])
            end = float(item["end"])
            duration = float(item.get("duration_s", end - start))
        except (KeyError, TypeError, ValueError):
            continue
        if end > start:
            events.append({"start": start, "end": end, "duration_s": duration})
    return events


def _events_in(events: list[dict[str, object]], start: float, end: float) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for event in events:
        try:
            event_start = float(event.get("start", 0.0))
        except (TypeError, ValueError):
            continue
        if start <= event_start < end:
            selected.append(event)
    return selected


def _incomplete_phrases(
    words: list[dict[str, object]],
    pauses: list[dict[str, float]],
    start: float,
    end: float,
) -> int:
    count = 0
    counted: set[int] = set()
    for pause in pauses:
        if not (start <= pause["start"] < end) or pause["duration_s"] < 0.5:
            continue
        previous_index: int | None = None
        for index, word in enumerate(words):
            if start <= float(word["end"]) <= pause["start"]:
                previous_index = index
        if previous_index is None or previous_index in counted:
            continue
        counted.add(previous_index)
        if str(words[previous_index]["word"]) in INCOMPLETE_ENDINGS:
            count += 1
    return count


def _speech_metrics(
    speech: dict[str, object], start: float, end: float, *, response_latency: bool = False
) -> dict[str, object]:
    duration = max(end - start, 1e-6)
    words = [
        word for word in _word_list(speech)
        if start <= (word["start"] + word["end"]) / 2.0 < end
    ]
    speech_s = sum(
        max(0.0, min(word["end"], end) - max(word["start"], start))
        for word in words
    )
    span = (words[-1]["end"] - words[0]["start"]) if words else 0.0
    pauses = _pause_events(speech)
    clipped_pauses: list[dict[str, float]] = []
    for pause in pauses:
        low = max(start, pause["start"])
        high = min(end, pause["end"])
        if high > low:
            clipped_pauses.append(
                {"start": low, "end": high, "duration_s": high - low}
            )
    pause_total = sum(item["duration_s"] for item in clipped_pauses)

    fillers = _events_in(speech.get("fillers", {}).get("events", []), start, end)  # type: ignore[union-attr]
    repetitions = _events_in(
        speech.get("repetitions", {}).get("events", []), start, end  # type: ignore[union-attr]
    )
    self_corrections = [
        event for event in repetitions if event.get("type") == "self_correction"
    ]
    immediate = [
        event for event in repetitions if event.get("type") == "immediate"
    ]
    unfinished = _incomplete_phrases(_word_list(speech), pauses, start, end)

    latency = None
    if response_latency:
        after = [word for word in _word_list(speech) if word["start"] >= start]
        if after:
            latency = round(float(after[0]["start"] - start), 3)

    return {
        "n_words": len(words),
        "wpm": round(len(words) / max(span, 1e-6) * 60.0, 2) if words else 0.0,
        "wpm_audio": round(len(words) / duration * 60.0, 2),
        "articulation_rate": round(len(words) / max(speech_s, 1e-6) * 60.0, 2),
        "speech_ratio": round(speech_s / duration, 4),
        "pause_ratio": round(max(0.0, 1.0 - speech_s / duration), 4),
        "pause_ratio_interword": round(pause_total / duration, 4),
        "pause_count": len(clipped_pauses),
        "pause_total_s": round(pause_total, 2),
        "pause_max_s": round(max((item["duration_s"] for item in clipped_pauses), default=0.0), 2),
        "fillers": len(fillers),
        "repetitions": len([event for event in repetitions if event.get("type") != "self_correction"]),
        "self_corrections": len(self_corrections),
        "stumbles": len(fillers) + len(immediate) + len(self_corrections),
        "incomplete_phrases": unfinished,
        "response_latency_s": latency,
    }


def _segment_specs(
    speech: dict[str, object], duration: float, questions: list[dict[str, object]]
) -> list[dict[str, object]]:
    duration = max(float(duration), 0.0)
    specs: list[dict[str, object]] = []

    def add(
        identifier: str,
        kind: str,
        label: str,
        start: float,
        end: float,
        **extra: object,
    ) -> None:
        start = max(0.0, min(float(start), duration))
        end = max(start, min(float(end), duration))
        if end - start >= MIN_SEGMENT_S:
            specs.append(
                {
                    "segment_id": identifier,
                    "kind": kind,
                    "label": label,
                    "start_s": round(start, 3),
                    "end_s": round(end, 3),
                    **extra,
                }
            )

    add("response_all", "response", "Entire response", 0.0, duration)
    if duration > 0:
        third = duration / 3.0
        add("part_beginning", "position", "Beginning third", 0.0, third)
        add("part_middle", "position", "Middle third", third, 2.0 * third)
        add("part_end", "position", "End third", 2.0 * third, duration)

    for size in WINDOW_SIZES:
        start = 0.0
        index = 0
        while start < duration - 1e-9:
            end = min(start + size, duration)
            if end - start >= min(1.0, size):
                add(
                    f"window_{int(size)}_{index:03d}",
                    "window",
                    f"{int(size)} s window {index + 1}",
                    start,
                    end,
                    window_s=size,
                )
            start += size
            index += 1

    pauses = [pause for pause in _pause_events(speech) if pause["duration_s"] >= PROLONGED_PAUSE_S]
    for index, pause in enumerate(pauses, start=1):
        add(
            f"pre_pause_{index:03d}",
            "pre_pause",
            f"Before prolonged pause {index}",
            max(0.0, pause["start"] - PAUSE_CONTEXT_S),
            pause["start"],
            reference_pause_start_s=round(pause["start"], 3),
            reference_pause_end_s=round(pause["end"], 3),
            reference_pause_duration_s=round(pause["duration_s"], 3),
        )
        add(
            f"post_pause_{index:03d}",
            "post_pause",
            f"After prolonged pause {index}",
            pause["end"],
            min(duration, pause["end"] + PAUSE_CONTEXT_S),
            reference_pause_start_s=round(pause["start"], 3),
            reference_pause_end_s=round(pause["end"], 3),
            reference_pause_duration_s=round(pause["duration_s"], 3),
        )

    for index, question in enumerate(questions, start=1):
        q_start = float(question["start_s"])
        q_end = float(question["end_s"])
        answer_start = max(q_end, 0.0)
        answer_end = duration
        for following in questions[index:]:
            candidate = float(following["start_s"])
            if candidate > answer_start:
                answer_end = min(answer_end, candidate)
                break
        add(
            f"answer_{question['id']}",
            "answer",
            f"Answer to {question['id']}",
            answer_start,
            answer_end,
            question_id=question["id"],
            question_start_s=round(q_start, 3),
            question_end_s=round(q_end, 3),
            response_latency=True,
        )

    return specs


def build_feature_table(
    speech: dict[str, object],
    acoustic: dict[str, object],
    duration: float,
    questions: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Return one row per required analysis unit."""
    rows: list[dict[str, object]] = []
    for spec in _segment_specs(speech, duration, questions or []):
        start = float(spec["start_s"])
        end = float(spec["end_s"])
        row: dict[str, object] = dict(spec)
        row["duration_s"] = round(end - start, 3)
        row.update(_speech_metrics(speech, start, end, response_latency=bool(spec.get("response_latency"))))
        row.update(_f0_metrics(acoustic, start, end))
        row.update(_energy_metrics(acoustic, start, end))
        if not spec.get("response_latency"):
            row["response_latency_s"] = None
        row.pop("response_latency", None)
        rows.append(row)
    return rows


def build_time_series(
    acoustic: dict[str, object], speech: dict[str, object], duration: float
) -> list[dict[str, object]]:
    """Frame-level F0, intensity, speech and pause flags."""
    energy_times, energy_db = _contour(acoustic, "energy", "db")
    pitch_times, pitch_hz = _contour(acoustic, "pitch", "hz")
    if energy_times.size:
        times = energy_times
    elif pitch_times.size:
        times = pitch_times
    else:
        times = np.arange(0.0, max(float(duration), 0.0), 0.01)

    def nearest(source_times: np.ndarray, values: np.ndarray) -> np.ndarray:
        if source_times.size == 0:
            return np.full(times.size, np.nan)
        indices = np.searchsorted(source_times, times).clip(0, source_times.size - 1)
        return values[indices]

    intensity = nearest(energy_times, energy_db)
    f0 = nearest(pitch_times, pitch_hz)
    words = _word_list(speech)
    pauses = _pause_events(speech)

    rows: list[dict[str, object]] = []
    for time_value, hz, db in zip(times, f0, intensity, strict=False):
        time_value = float(time_value)
        speech_flag = any(word["start"] <= time_value < word["end"] for word in words)
        pause_flag = any(pause["start"] <= time_value < pause["end"] for pause in pauses)
        rows.append(
            {
                "time_s": round(time_value, 3),
                "f0_hz": round(float(hz), 2) if np.isfinite(hz) and hz > 0 else None,
                "intensity_db": round(float(db), 2) if np.isfinite(db) else None,
                "speech": int(speech_flag),
                "pause": int(pause_flag),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_feature_bundle(
    report: dict[str, object],
    output_dir: Path | str,
    *,
    include_egemaps: bool = False,
    audio_path: Path | str | None = None,
) -> dict[str, Path]:
    """Write feature CSV/JSON, time-series CSV/JSON and a zip bundle."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    features = list(report.get("features") or [])
    if not features:
        features = build_feature_table(
            report.get("speech", {}),  # type: ignore[arg-type]
            report.get("acoustic", {}),  # type: ignore[arg-type]
            float(report.get("duration_s") or 0.0),
        )

    metadata: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": report.get("meta", {}).get("source") if isinstance(report.get("meta"), dict) else None,
        "egemaps_included": False,
        "egemaps_features": 0,
    }

    if include_egemaps:
        if not audio_path:
            raise ValueError("eGeMAPS export needs the source audio path")
        from src.analysis.pipeline import load_audio
        from src.features.egemaps import extract_egemaps_from_signal, feature_names

        samples = load_audio(audio_path)
        names = feature_names()
        for row in features:
            start = max(0, int(round(float(row["start_s"]) * 16000)))
            end = min(samples.size, int(round(float(row["end_s"]) * 16000)))
            chunk = samples[start:end]
            if chunk.size < int(MIN_SEGMENT_S * 16000):
                vector = np.full(len(names), np.nan, dtype=np.float32)
            else:
                vector = extract_egemaps_from_signal(chunk, 16000)
            for name, value in zip(names, vector, strict=False):
                row[f"egemaps_{name}"] = round(float(value), 6) if np.isfinite(value) else None
        metadata["egemaps_included"] = True
        metadata["egemaps_features"] = len(names)

    time_series = build_time_series(
        report.get("acoustic", {}),  # type: ignore[arg-type]
        report.get("speech", {}),  # type: ignore[arg-type]
        float(report.get("duration_s") or 0.0),
    )

    feature_csv = output / "features.csv"
    feature_json = output / "features.json"
    series_csv = output / "time_series.csv"
    series_json = output / "time_series.json"
    _write_csv(feature_csv, features)
    _write_json(
        feature_json,
        {
            "metadata": metadata,
            "features": features,
            "time_series_rows": len(time_series),
        },
    )
    _write_csv(series_csv, time_series)
    _write_json(
        series_json,
        {"metadata": metadata, "time_series": time_series},
    )

    archive = output / "feature_export.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in (feature_csv, feature_json, series_csv, series_json):
            bundle.write(path, arcname=path.name)

    return {
        "features_csv": feature_csv,
        "features_json": feature_json,
        "time_series_csv": series_csv,
        "time_series_json": series_json,
        "archive": archive,
    }


__all__ = [
    "PAUSE_CONTEXT_S",
    "PROLONGED_PAUSE_S",
    "WINDOW_SIZES",
    "build_feature_table",
    "build_time_series",
    "export_feature_bundle",
    "parse_questions",
]
