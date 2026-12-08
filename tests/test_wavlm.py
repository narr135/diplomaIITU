"""WavLM pooling helpers (no model download)."""

from __future__ import annotations

import torch

from src.features.wavlm import feature_names, pool_hidden


def test_feature_names_count() -> None:
    names = feature_names(3)
    assert names == ["wavlm_0000", "wavlm_0001", "wavlm_0002", "wavlm_0003", "wavlm_0004", "wavlm_0005"]


def test_pool_hidden_masks_padding() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]],
            [[2.0, 2.0], [4.0, 4.0], [100.0, 100.0]],
        ]
    )
    lengths = torch.tensor([2, 3])

    pooled = pool_hidden(hidden, lengths)

    assert pooled.shape == (2, 4)
    assert torch.allclose(pooled[0], torch.tensor([2.0, 2.0, 1.0, 1.0]))
    assert torch.allclose(pooled[1, :2], torch.tensor([35.3333, 35.3333]), atol=1e-3)
