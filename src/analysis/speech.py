"""Speech analysis from word-level timestamps.

Pauses are measured between ASR words; filler and repetition counts come from
the transcript and therefore inherit Whisper's tendency to clean up disfluent
speech. The counts are indicative, not verbatim.
"""

from __future__ import annotations

import string

PAUSE_MIN_S = 0.3

HESITATIONS = {
    "um", "umm", "uh", "uhh", "er", "erm", "ah", "eh", "hmm", "mm", "mmm",
}
DISCOURSE_MARKERS = {
    "well", "like", "so", "right", "okay", "ok", "actually", "basically",
    "literally", "anyway",
}
FILLER_PHRASES = {
    "you know", "i mean", "sort of", "kind of", "or something", "and stuff", "you see",
}
SELF_CORRECTION_PHRASES = {
    "i mean", "sorry", "let me start over", "no wait", "or rather", "i meant",
    "actually no", "wait no",
}

_PUNCTUATION = str.maketrans("", "", string.punctuation)


def clean_token(token: str) -> str:
    return token.lower().translate(_PUNCTUATION).strip()


def _prepare(words: list[dict[str, object]]) -> list[dict[str, object]]:
    prepared: list[dict[str, object]] = []
    for word in words:
        token = clean_token(str(word.get("word", "")))
        try:
            start = float(word.get("start", 0.0))
            end = float(word.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if not token or end <= start:
            continue
        prepared.append({"word": token, "start": start, "end": end})
    prepared.sort(key=lambda item: float(item["start"]))
    return prepared


def _match_phrases(prepared: list[dict[str, object]], phrases: set[str]) -> list[dict[str, object]]:
    ordered = sorted(phrases, key=lambda phrase: len(phrase.split()), reverse=True)
    events: list[dict[str, object]] = []
    index = 0
    while index < len(prepared):
        matched: str | None = None
        for phrase in ordered:
            parts = phrase.split()
            window = prepared[index : index + len(parts)]
            if len(window) == len(parts) and [item["word"] for item in window] == parts:
                matched = phrase
                break
        if matched is not None:
            events.append({"text": matched, "start": float(prepared[index]["start"])})
            index += len(matched.split())
        else:
            index += 1
    return events


def _pauses(prepared: list[dict[str, object]]) -> list[dict[str, float]]:
    events: list[dict[str, float]] = []
    for previous, current in zip(prepared, prepared[1:], strict=False):
        gap = float(current["start"]) - float(previous["end"])
        if gap >= PAUSE_MIN_S:
            events.append(
                {
                    "start": round(float(previous["end"]), 3),
                    "end": round(float(current["start"]), 3),
                    "duration_s": round(gap, 3),
                }
            )
    return events


def _repetitions(prepared: list[dict[str, object]]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    words = [str(item["word"]) for item in prepared]

    for index in range(1, len(words)):
        if words[index] == words[index - 1]:
            events.append(
                {
                    "type": "immediate",
                    "text": f"{words[index - 1]} {words[index]}",
                    "start": float(prepared[index - 1]["start"]),
                }
            )

    for size in (2, 3):
        for index in range(0, len(words) - 2 * size + 1):
            if words[index : index + size] == words[index + size : index + 2 * size]:
                events.append(
                    {
                        "type": f"repeated_{size}-gram",
                        "text": " ".join(words[index : index + 2 * size]),
                        "start": float(prepared[index]["start"]),
                    }
                )

    for event in _match_phrases(prepared, SELF_CORRECTION_PHRASES):
        events.append({"type": "self_correction", **event})
    return events


def analyze_speech(words: list[dict[str, object]], audio_duration_s: float) -> dict[str, object]:
    prepared = _prepare(words)
    if not prepared:
        return {
            "n_words": 0,
            "transcript": "",
            "span_s": 0.0,
            "wpm": None,
            "wpm_audio": None,
            "articulation_rate": None,
            "pauses": {"count": 0, "total_s": 0.0, "mean_s": 0.0, "max_s": 0.0,
                        "ratio": 0.0, "leading_s": 0.0, "trailing_s": 0.0, "events": []},
            "fillers": {"count": 0, "per_minute": 0.0, "counts": {}, "events": []},
            "repetitions": {"count": 0, "per_minute": 0.0, "events": []},
            "words": [],
        }

    transcript = " ".join(str(item["word"]) for item in prepared)
    span = float(prepared[-1]["end"]) - float(prepared[0]["start"])
    span = max(span, 1e-6)
    pause_events = _pauses(prepared)
    pause_total = float(sum(event["duration_s"] for event in pause_events))
    leading = max(0.0, float(prepared[0]["start"]))
    trailing = max(0.0, float(audio_duration_s) - float(prepared[-1]["end"]))

    filler_events: list[dict[str, object]] = []
    for item in prepared:
        word = str(item["word"])
        if word in HESITATIONS:
            filler_events.append({"text": word, "start": float(item["start"]), "type": "hesitation"})
        elif word in DISCOURSE_MARKERS:
            filler_events.append({"text": word, "start": float(item["start"]), "type": "discourse"})
    for event in _match_phrases(prepared, FILLER_PHRASES):
        filler_events.append({"type": "phrase", **event})

    counts: dict[str, int] = {}
    for event in filler_events:
        text = str(event["text"])
        counts[text] = counts.get(text, 0) + 1

    repetition_events = _repetitions(prepared)
    minutes = span / 60.0

    return {
        "n_words": len(prepared),
        "transcript": transcript,
        "span_s": round(span, 2),
        "wpm": round(len(prepared) / span * 60.0, 1),
        "wpm_audio": round(len(prepared) / max(audio_duration_s, 1e-6) * 60.0, 1),
        "articulation_rate": round(
            len(prepared) / max(span - pause_total, 1e-6) * 60.0, 1
        ),
        "pauses": {
            "count": len(pause_events),
            "total_s": round(pause_total, 2),
            "mean_s": round(pause_total / len(pause_events), 2) if pause_events else 0.0,
            "max_s": round(max((event["duration_s"] for event in pause_events), default=0.0), 2),
            "ratio": round(pause_total / span, 4),
            "leading_s": round(leading, 2),
            "trailing_s": round(trailing, 2),
            "events": pause_events,
        },
        "fillers": {
            "count": len(filler_events),
            "per_minute": round(len(filler_events) / max(minutes, 1e-6), 2),
            "counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
            "events": filler_events,
        },
        "repetitions": {
            "count": len(repetition_events),
            "per_minute": round(len(repetition_events) / max(minutes, 1e-6), 2),
            "events": repetition_events,
        },
        "words": [
            {"word": item["word"], "start": item["start"], "end": item["end"]}
            for item in prepared
        ],
    }


def highlight_transcript(analysis: dict[str, object]) -> str:
    """Mark filler tokens with brackets for the report/UI."""
    filler_tokens: set[str] = set()
    for event in analysis["fillers"]["events"]:  # type: ignore[index]
        filler_tokens.update(str(event["text"]).split())
    tokens = [str(item["word"]) for item in analysis["words"]]  # type: ignore[index]
    return " ".join(f"[{token}]" if token in filler_tokens else token for token in tokens)


__all__ = [
    "PAUSE_MIN_S",
    "analyze_speech",
    "clean_token",
    "highlight_transcript",
]
