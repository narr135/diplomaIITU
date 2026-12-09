"""Content assessment against an instructor model answer.

Two signals are combined:

* semantic coverage/relevance from sentence embeddings and cosine similarity,
* key-term coverage from normalized phrase matching (with optional aliases).

The semantic score rewards a response that covers the model-answer sentences
and stays on topic. Key-term coverage rewards explicit use of required terms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "content.yaml"

DEFAULTS: dict[str, object] = {
    "embedding_model": DEFAULT_MODEL,
    "semantic_weight": 0.7,
    "key_term_weight": 0.3,
    "coverage_weight": 0.7,
    "relevance_weight": 0.3,
    "similarity_low": 0.20,
    "similarity_high": 0.70,
    "max_words_per_unit": 80,
    "tasks": [],
}


def _merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_content_config(path: Path | str | None = None) -> dict:
    import yaml

    config = _merge(DEFAULTS, {})
    target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if target.exists():
        loaded = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            config = _merge(config, loaded)
    return config


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(min(high, max(low, value)))


def _normalise(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def split_units(text: str, max_words: int = 80) -> list[str]:
    """Split into sentence-like units, falling back to word windows."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    units: list[str] = []
    for part in parts:
        words = part.split()
        if len(words) <= max_words:
            units.append(part)
        else:
            for start in range(0, len(words), max_words):
                units.append(" ".join(words[start : start + max_words]))
    return units


@dataclass
class TextEncoder:
    tokenizer: object
    model: object
    device: str = "cpu"
    max_length: int = 256

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model(**inputs)
        hidden = output.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)


@lru_cache(maxsize=1)
def load_encoder(model_name: str = DEFAULT_MODEL) -> TextEncoder:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return TextEncoder(tokenizer=tokenizer, model=model)


def parse_key_terms(value: str | list[str] | None) -> list[list[str]]:
    """Return a list of term groups; each group is a term plus aliases."""
    if value is None:
        return []
    items = value if isinstance(value, list) else re.split(r"[\n,;]+", str(value))
    groups: list[list[str]] = []
    for item in items:
        parts = [part.strip() for part in str(item).split("|") if part.strip()]
        if parts:
            groups.append(parts)
    return groups


def key_term_matches(
    response: str, groups: list[list[str]]
) -> dict[str, object]:
    normalized = f" {_normalise(response)} "
    found: list[str] = []
    missing: list[str] = []
    for group in groups:
        aliases = [_normalise(alias) for alias in group if _normalise(alias)]
        present = any(
            re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized) for alias in aliases
        )
        if present:
            found.append(group[0])
        else:
            missing.append(group[0])
    total = len(groups)
    coverage = (len(found) / total) if total else 0.0
    return {
        "found": found,
        "missing": missing,
        "count": total,
        "coverage": round(coverage, 4),
    }


def _cosine_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.size == 0 or right.size == 0:
        return np.zeros((left.shape[0], right.shape[0]), dtype=np.float32)
    return np.clip(left @ right.T, -1.0, 1.0)


def assess_content(
    response: str,
    model_answer: str,
    key_terms: str | list[str] | None = None,
    *,
    config: dict | None = None,
    encoder: TextEncoder | None = None,
) -> dict[str, object]:
    settings = config or load_content_config()
    answer_text = str(model_answer or "").strip()
    response_text = str(response or "").strip()
    if not answer_text:
        return {
            "available": False,
            "reason": "no model answer supplied",
            "score": None,
            "recommendations": [],
        }

    model_units = split_units(answer_text, int(settings["max_words_per_unit"]))
    response_units = split_units(response_text, int(settings["max_words_per_unit"]))
    if not response_units:
        return {
            "available": True,
            "semantic_similarity": 0.0,
            "coverage": 0.0,
            "relevance": 0.0,
            "semantic_score": 0.0,
            "content_score": 0.0,
            "key_terms": {"found": [], "missing": [], "count": 0, "coverage": 0.0},
            "units": {"model": len(model_units), "response": 0},
            "recommendations": [
                {
                    "criterion": "content",
                    "severity": "warn",
                    "message": "No speech was detected, so content could not be assessed.",
                }
            ],
        }

    text_encoder = encoder or load_encoder(str(settings["embedding_model"]))
    model_embeddings = text_encoder.encode(model_units)
    response_embeddings = text_encoder.encode(response_units)
    similarities = _cosine_matrix(response_embeddings, model_embeddings)
    coverage = float(similarities.max(axis=0).mean())
    relevance = float(similarities.max(axis=1).mean())
    semantic = (
        float(settings["coverage_weight"]) * coverage
        + float(settings["relevance_weight"]) * relevance
    )
    whole = float(
        _cosine_matrix(
            response_embeddings.mean(axis=0, keepdims=True),
            model_embeddings.mean(axis=0, keepdims=True),
        )[0, 0]
    )
    low = float(settings["similarity_low"])
    high = float(settings["similarity_high"])
    semantic_score = 100.0 * _clamp((semantic - low) / max(high - low, 1e-6))
    semantic_score = min(100.0, max(0.0, semantic_score))

    terms = key_term_matches(response_text, parse_key_terms(key_terms))
    key_term_score = float(terms["coverage"]) * 100.0
    content_score = (
        float(settings["semantic_weight"]) * semantic_score
        + float(settings["key_term_weight"]) * key_term_score
    )
    content_score = round(min(100.0, max(0.0, content_score)), 1)

    recommendations: list[dict[str, str]] = []
    if content_score < 50:
        recommendations.append(
            {
                "criterion": "content",
                "severity": "warn",
                "message": "The answer covers only part of the model answer. "
                           "Review the main points and include them explicitly.",
            }
        )
    elif content_score < 75:
        recommendations.append(
            {
                "criterion": "content",
                "severity": "info",
                "message": "The answer is relevant but could cover the model answer more fully.",
            }
        )
    if terms["missing"]:
        listed = ", ".join(str(term) for term in terms["missing"][:5])
        recommendations.append(
            {
                "criterion": "content",
                "severity": "info",
                "message": f"Missing key terms: {listed}.",
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "criterion": "content",
                "severity": "good",
                "message": "The answer covers the model answer and uses the required terms.",
            }
        )

    return {
        "available": True,
        "semantic_similarity": round(whole, 4),
        "coverage": round(coverage, 4),
        "relevance": round(relevance, 4),
        "semantic": round(semantic, 4),
        "semantic_score": round(semantic_score, 1),
        "key_terms": {
            "found": terms["found"],
            "missing": terms["missing"],
            "count": terms["count"],
            "coverage": terms["coverage"],
        },
        "key_term_score": round(key_term_score, 1),
        "content_score": content_score,
        "score": content_score,
        "units": {"model": len(model_units), "response": len(response_units)},
        "recommendations": recommendations,
    }


__all__ = [
    "DEFAULT_MODEL",
    "TextEncoder",
    "assess_content",
    "key_term_matches",
    "load_content_config",
    "load_encoder",
    "parse_key_terms",
    "split_units",
]
