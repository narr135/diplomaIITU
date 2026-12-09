"""Rubric scoring and student-facing recommendations.

The rubric combines acoustic and speech metrics into four 0-100 criteria and a
weighted total. It is deliberately transparent: every recommendation points at
the metric that triggered it, and all thresholds live in ``configs/rubric.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "rubric.yaml"

DEFAULTS: dict[str, object] = {
    "weights": {
        "content": 0.30,
        "fluency": 0.30,
        "pace": 0.15,
        "vocal_stability": 0.15,
        "loudness": 0.10,
    },
    "pace": {
        "target_low_wpm": 60.0,
        "target_high_wpm": 120.0,
        "zero_at_distance": 40.0,
    },
    "fluency": {
        "pause_ratio_good": 0.20,
        "pause_ratio_bad": 0.45,
        "filler_good_per_min": 2.0,
        "filler_bad_per_min": 10.0,
        "repetition_good_per_min": 0.5,
        "repetition_bad_per_min": 4.0,
        "model_gate": 0.55,
        "component_weights": {"pauses": 0.5, "fillers": 0.3, "repetitions": 0.2},
        "level_scores": {"low": 20, "medium": 60, "high": 90},
    },
    "vocal": {
        "jitter_good_pct": 1.0,
        "jitter_bad_pct": 3.0,
        "shimmer_good_pct": 3.5,
        "shimmer_bad_pct": 8.0,
        "hnr_good_db": 20.0,
        "hnr_bad_db": 10.0,
        "fallback_semitone_low": 1.2,
        "fallback_semitone_high": 6.0,
        "fallback_zero_at": 3.0,
    },
    "loudness": {
        "std_good_db": 2.0,
        "std_bad_db": 8.0,
        "zero_at_db": 6.0,
        "clipping_penalty_max": 30.0,
    },
}


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_rubric(path: Path | str | None = None) -> dict:
    import yaml

    config = _merge(DEFAULTS, {})
    target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if target.exists():
        loaded = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            config = _merge(config, loaded)
    return config


def _clamp(value: float) -> float:
    return float(min(100.0, max(0.0, value)))


def _low_good(value: float | None, good: float, bad: float) -> float | None:
    if value is None:
        return None
    if value <= good:
        return 100.0
    if value >= bad:
        return 0.0
    return _clamp(100.0 * (bad - value) / (bad - good))


def _high_good(value: float | None, good: float, bad: float) -> float | None:
    if value is None:
        return None
    if value >= good:
        return 100.0
    if value <= bad:
        return 0.0
    return _clamp(100.0 * (value - bad) / (good - bad))


def _band(value: float | None, low: float, high: float, zero_at: float) -> float | None:
    if value is None:
        return None
    if low <= value <= high:
        return 100.0
    distance = low - value if value < low else value - high
    return _clamp(100.0 * (1.0 - distance / zero_at))


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def score_fluency(
    speech: dict[str, object], config: dict, level: str | None = None
) -> tuple[float | None, dict[str, float | None]]:
    fluency = config["fluency"]
    pauses = speech.get("pauses", {})
    fillers = speech.get("fillers", {})
    repetitions = speech.get("repetitions", {})

    parts = {
        "pauses": _low_good(
            pauses.get("ratio"), fluency["pause_ratio_good"], fluency["pause_ratio_bad"]
        ),
        "fillers": _low_good(
            fillers.get("per_minute"),
            fluency["filler_good_per_min"],
            fluency["filler_bad_per_min"],
        ),
        "repetitions": _low_good(
            repetitions.get("per_minute"),
            fluency["repetition_good_per_min"],
            fluency["repetition_bad_per_min"],
        ),
    }
    weights = fluency["component_weights"]
    available = sum(weights[key] for key, value in parts.items() if value is not None)
    if available <= 0:
        return None, parts
    rule_score = sum(
        weights[key] * value for key, value in parts.items() if value is not None
    ) / available

    if level in fluency["level_scores"]:
        blended = 0.5 * rule_score + 0.5 * float(fluency["level_scores"][level])
        return _clamp(blended), parts
    return _clamp(rule_score), parts


def score_pace(speech: dict[str, object], config: dict) -> float | None:
    pace = config["pace"]
    return _band(
        speech.get("wpm"),
        pace["target_low_wpm"],
        pace["target_high_wpm"],
        pace["zero_at_distance"],
    )


def score_vocal(
    acoustic: dict[str, object],
    vowel: dict[str, object] | None,
    config: dict,
) -> tuple[float | None, bool]:
    vocal = config["vocal"]
    if vowel and vowel.get("valid"):
        parts = [
            _low_good(vowel.get("jitter_pct"), vocal["jitter_good_pct"], vocal["jitter_bad_pct"]),
            _low_good(vowel.get("shimmer_pct"), vocal["shimmer_good_pct"], vocal["shimmer_bad_pct"]),
            _high_good(vowel.get("hnr_db"), vocal["hnr_good_db"], vocal["hnr_bad_db"]),
        ]
        return _mean(parts), False

    pitch = acoustic.get("pitch", {})
    parts = [
        _band(
            pitch.get("semitone_std"),
            vocal["fallback_semitone_low"],
            vocal["fallback_semitone_high"],
            vocal["fallback_zero_at"],
        ),
        _band(pitch.get("voiced_ratio"), 0.35, 0.95, 0.3),
    ]
    return _mean(parts), True


def score_loudness(acoustic: dict[str, object], config: dict) -> float | None:
    loudness = config["loudness"]
    energy = acoustic.get("energy", {})
    quality = acoustic.get("quality", {})
    base = _band(energy.get("std_db"), loudness["std_good_db"], loudness["std_bad_db"], loudness["zero_at_db"])
    if base is None:
        return None
    clipping = float(quality.get("clipping_ratio") or 0.0)
    penalty = min(loudness["clipping_penalty_max"], clipping * 3000.0)
    return _clamp(base - penalty)


def _grade(overall: float) -> str:
    if overall >= 90:
        return "excellent"
    if overall >= 75:
        return "good"
    if overall >= 60:
        return "fair"
    return "needs_practice"


def _recommendations(
    scores: dict[str, float],
    speech: dict[str, object],
    acoustic: dict[str, object],
    vowel: dict[str, object] | None,
    config: dict,
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    pace = config["pace"]
    fluency = config["fluency"]
    vocal = config["vocal"]
    loudness = config["loudness"]

    wpm = speech.get("wpm")
    if wpm is not None:
        if float(wpm) < pace["target_low_wpm"]:
            items.append({
                "criterion": "pace", "severity": "warn",
                "message": f"Speaking rate is {wpm:.0f} WPM, which is slow. Aim for "
                           f"{pace['target_low_wpm']:.0f}-{pace['target_high_wpm']:.0f} WPM.",
            })
        elif float(wpm) > pace["target_high_wpm"]:
            items.append({
                "criterion": "pace", "severity": "warn",
                "message": f"Speaking rate is {wpm:.0f} WPM, which is fast. Slow down to "
                           f"{pace['target_low_wpm']:.0f}-{pace['target_high_wpm']:.0f} WPM.",
            })

    pauses = speech.get("pauses", {})
    ratio = pauses.get("ratio")
    if ratio is not None and float(ratio) > fluency["pause_ratio_bad"]:
        items.append({
            "criterion": "fluency", "severity": "warn",
            "message": f"Pauses take {float(ratio) * 100:.0f}% of your speaking time. "
                       "Aim to keep silent gaps under 20%.",
        })
    elif ratio is not None and float(ratio) > fluency["pause_ratio_good"]:
        items.append({
            "criterion": "fluency", "severity": "info",
            "message": f"Pauses take {float(ratio) * 100:.0f}% of your speaking time. "
                       "Try to link phrases a little more smoothly.",
        })

    fillers = speech.get("fillers", {})
    filler_rate = fillers.get("per_minute")
    if filler_rate is not None and float(filler_rate) > fluency["filler_bad_per_min"]:
        items.append({
            "criterion": "fluency", "severity": "warn",
            "message": f"You used about {float(filler_rate):.1f} filler words per minute. "
                       "Replace them with a short silent pause.",
        })

    repetitions = speech.get("repetitions", {})
    repetition_rate = repetitions.get("per_minute")
    if repetition_rate is not None and float(repetition_rate) > fluency["repetition_bad_per_min"]:
        items.append({
            "criterion": "fluency", "severity": "warn",
            "message": "Several repeated words or restarts were detected. "
                       "Plan the next phrase briefly instead of restarting it.",
        })

    if vowel and vowel.get("valid"):
        if vowel.get("jitter_pct") is not None and float(vowel["jitter_pct"]) > vocal["jitter_bad_pct"]:
            items.append({
                "criterion": "vocal_stability", "severity": "info",
                "message": "Vocal stability is low on the sustained vowel. "
                           "Try steady breathing and a relaxed, consistent pitch.",
            })
    else:
        pitch = acoustic.get("pitch", {})
        semitone_std = pitch.get("semitone_std")
        if semitone_std is not None and float(semitone_std) < vocal["fallback_semitone_low"]:
            items.append({
                "criterion": "vocal_stability", "severity": "info",
                "message": "Intonation is quite flat. Add a little pitch variation to "
                           "keep the listener engaged.",
            })

    energy = acoustic.get("energy", {})
    if energy.get("std_db") is not None and float(energy["std_db"]) > loudness["std_bad_db"]:
        items.append({
            "criterion": "loudness", "severity": "info",
            "message": "Loudness varies a lot. Keep a consistent distance from the "
                       "microphone and a steady voice level.",
        })

    quality = acoustic.get("quality", {})
    for reason in quality.get("reasons", []):
        items.append({
            "criterion": "recording", "severity": "warn",
            "message": f"Recording quality issue: {reason}. Re-record in a quieter "
                       "room for more reliable feedback.",
        })

    if not any(item["severity"] == "warn" for item in items):
        items.append({
            "criterion": "overall", "severity": "good",
            "message": "Good job: your pace, pauses and vocal delivery are in a "
                       "comfortable range.",
        })
    return items


def evaluate(
    acoustic: dict[str, object],
    speech: dict[str, object],
    *,
    vowel: dict[str, object] | None = None,
    fluency_level: str | None = None,
    content: dict[str, object] | None = None,
    fluency_gated: bool = False,
    config: dict | None = None,
) -> dict[str, object]:
    rubric = config or load_rubric()

    fluency, fluency_parts = score_fluency(speech, rubric, fluency_level)
    pace = score_pace(speech, rubric)
    vocal, vocal_approximate = score_vocal(acoustic, vowel, rubric)
    loudness = score_loudness(acoustic, rubric)
    content_score = (
        float(content["score"])
        if content and content.get("available") and content.get("score") is not None
        else None
    )

    scores = {
        "content": content_score,
        "fluency": fluency,
        "pace": pace,
        "vocal_stability": vocal,
        "loudness": loudness,
    }
    weights = rubric["weights"]
    available = {
        key: weights[key] for key, value in scores.items() if value is not None
    }
    total_weight = sum(available.values())
    overall = (
        sum(float(scores[key]) * weight for key, weight in available.items()) / total_weight
        if total_weight > 0
        else 0.0
    )

    rounded_scores = {
        key: (round(float(value), 1) if value is not None else None)
        for key, value in scores.items()
    }
    if fluency_level is None and fluency is not None:
        fluency_level = "high" if fluency >= 80 else "medium" if fluency >= 55 else "low"

    recommendations = _recommendations(rounded_scores, speech, acoustic, vowel, rubric)
    if content and content.get("available"):
        recommendations = [*recommendations, *content.get("recommendations", [])]

    return {
        "scores": rounded_scores,
        "weights": weights,
        "overall": round(overall, 1),
        "grade": _grade(overall),
        "fluency_level": fluency_level,
        "fluency_gated": fluency_gated,
        "fluency_components": {
            key: (round(float(value), 1) if value is not None else None)
            for key, value in fluency_parts.items()
        },
        "vocal_stability_approximate": vocal_approximate,
        "content_available": bool(content and content.get("available")),
        "recommendations": recommendations,
    }


__all__ = [
    "DEFAULTS",
    "evaluate",
    "load_rubric",
    "score_fluency",
    "score_loudness",
    "score_pace",
    "score_vocal",
]
