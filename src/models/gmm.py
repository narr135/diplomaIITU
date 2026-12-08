"""GMM baseline on frame-level LFCC features.

One diagonal-covariance GMM is trained per class. A segment is scored with the
log-likelihood ratio ``mean(log p(x | spoof)) - mean(log p(x | bonafide))``,
which is the standard GMM anti-spoofing score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GmmScorer:
    n_components: int = 8
    covariance_type: str = "diag"
    reg_covar: float = 1e-3
    max_frames_per_class: int = 200_000
    max_iter: int = 200
    random_state: int = 1337
    models_: dict[int, object] = field(default_factory=dict, init=False)

    def _sample_frames(self, frames: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        if not frames:
            raise ValueError("no frames provided for class")
        order = rng.permutation(len(frames))
        selected: list[np.ndarray] = []
        total = 0
        for index in order:
            block = frames[index]
            if total + block.shape[0] > self.max_frames_per_class:
                remaining = self.max_frames_per_class - total
                if remaining > 0:
                    selected.append(block[:remaining])
                break
            selected.append(block)
            total += block.shape[0]
        return np.concatenate(selected, axis=0)

    def fit(self, frames: list[np.ndarray], labels: np.ndarray) -> GmmScorer:
        from sklearn.mixture import GaussianMixture

        targets = np.asarray(labels, dtype=np.int64)
        if len(frames) != targets.shape[0]:
            raise ValueError("frames and labels differ in length")

        rng = np.random.default_rng(self.random_state)
        for label in (0, 1):
            class_frames = [
                frame for frame, target in zip(frames, targets, strict=True) if target == label
            ]
            sampled = self._sample_frames(class_frames, rng)
            model = GaussianMixture(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                reg_covar=self.reg_covar,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
            model.fit(sampled)
            self.models_[label] = model
        return self

    def score(self, frames: list[np.ndarray]) -> np.ndarray:
        if set(self.models_) != {0, 1}:
            raise RuntimeError("GmmScorer must be fitted before scoring")
        bonafide = self.models_[0]
        spoof = self.models_[1]
        return np.asarray(
            [float(spoof.score(frame) - bonafide.score(frame)) for frame in frames],
            dtype=np.float64,
        )
