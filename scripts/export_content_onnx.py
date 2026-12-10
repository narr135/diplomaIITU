#!/usr/bin/env python3
"""Export the MiniLM sentence encoder and tokenizer for lean production.

Run this in the dev image (torch + transformers + optimum). Production only
needs ``tokenizers`` and ``onnxruntime``.

    python3 -m scripts.export_content_onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.analysis.content import DEFAULT_MODEL
from src.config import load_settings

MAX_LENGTH = 256


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=settings.models_dir / "minilm")
    parser.add_argument("--parity-texts", type=int, default=3)
    args = parser.parse_args(argv)

    import onnxruntime as ort
    import torch
    from optimum.exporters.onnx import main_export
    from transformers import AutoModel, AutoTokenizer

    args.output.mkdir(parents=True, exist_ok=True)
    main_export(
        args.model,
        output=args.output,
        task="feature-extraction",
        opset=17,
    )
    model_path = args.output / "model.onnx"
    if not model_path.exists():
        raise SystemExit(f"optimum did not write {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.output)
    try:
        model = AutoModel.from_pretrained(args.model, attn_implementation="eager").eval()
    except (TypeError, ValueError):
        model = AutoModel.from_pretrained(args.model).eval()

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    names = {item.name for item in session.get_inputs()}
    texts = [
        "the project detects synthetic speech",
        "a different sentence with more words to test positions",
    ][: args.parity_texts]
    differences: list[float] = []
    for text in texts:
        batch = tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        feed = {
            "input_ids": batch["input_ids"].numpy(),
            "attention_mask": batch["attention_mask"].numpy(),
        }
        if "token_type_ids" in names:
            feed["token_type_ids"] = batch.get(
                "token_type_ids", torch.zeros_like(batch["input_ids"])
            ).numpy()
        with torch.inference_mode():
            tensor_feed = {key: torch.tensor(value) for key, value in feed.items()}
            hidden = model(**tensor_feed).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            reference = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            reference = torch.nn.functional.normalize(reference, p=2, dim=1).numpy()
        onnx_hidden = session.run(None, feed)[0]
        mask_np = feed["attention_mask"][..., None].astype(np.float32)
        onnx_pooled = (onnx_hidden * mask_np).sum(axis=1) / np.maximum(
            mask_np.sum(axis=1), 1.0
        )
        onnx_pooled = onnx_pooled / np.maximum(
            np.linalg.norm(onnx_pooled, axis=1, keepdims=True), 1e-9
        )
        differences.append(float(np.max(np.abs(onnx_pooled - reference))))

    (args.output / "model_meta.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "max_length": MAX_LENGTH,
                "hidden_size": int(model.config.hidden_size),
                "inputs": sorted(names),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "model_bytes": model_path.stat().st_size,
                "parity_max_abs": max(differences) if differences else None,
                "inputs": sorted(names),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
