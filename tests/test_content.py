"""Content assessment: semantic coverage and key-term matching."""

from __future__ import annotations

import numpy as np

from src.analysis.content import (
    assess_content,
    key_term_matches,
    load_content_config,
    parse_key_terms,
    split_units,
)


class _FakeEncoder:
    def __init__(self) -> None:
        self.vectors = {
            "alpha": np.asarray([1.0, 0.0]),
            "beta": np.asarray([0.0, 1.0]),
            "hello": np.asarray([1.0, 0.0]),
            "there": np.asarray([0.0, 1.0]),
        }

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = np.zeros(2)
            for word in text.lower().replace(".", " ").replace(",", " ").split():
                vector += self.vectors.get(word, np.asarray([0.5, 0.5]))
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.stack(rows) if rows else np.zeros((0, 2))


def test_sentence_splitting_and_word_windows() -> None:
    assert split_units("One. Two! Three?") == ["One.", "Two!", "Three?"]
    long_text = " ".join(f"w{index}" for index in range(200))
    units = split_units(long_text, max_words=80)
    assert len(units) == 3
    assert all(len(unit.split()) <= 80 for unit in units)


def test_key_terms_and_aliases() -> None:
    groups = parse_key_terms("synthetic speech|cloned voice\nkey term")
    result = key_term_matches("The cloned voice was clear and the key term appeared.", groups)

    assert result["found"] == ["synthetic speech", "key term"]
    assert result["missing"] == []
    assert result["coverage"] == 1.0


def test_missing_key_terms() -> None:
    result = key_term_matches("Only one point is present.", parse_key_terms(["point", "other"]))

    assert result["found"] == ["point"]
    assert result["missing"] == ["other"]
    assert result["coverage"] == 0.5


def test_assess_content_scores_partial_coverage() -> None:
    config = load_content_config()
    result = assess_content(
        "alpha.",
        "alpha. beta.",
        ["alpha"],
        config=config,
        encoder=_FakeEncoder(),
    )

    assert result["available"] is True
    assert result["coverage"] == 0.5
    assert result["relevance"] == 1.0
    assert result["key_terms"]["found"] == ["alpha"]
    assert 85.0 <= float(result["score"]) <= 100.0


def test_missing_model_answer_is_skipped() -> None:
    result = assess_content("alpha.", "", [])

    assert result["available"] is False
    assert result["score"] is None
