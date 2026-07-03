"""Spectrogram augmentations for contrastive / BYOL-style pretraining.

Transforms operate on a ``(n_mels, n_frames)`` log-mel spectrogram and return a
new array (inputs are never modified in place). Each transform owns a NumPy
``Generator`` so that pipelines are reproducible when seeded.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from sonobase.types import Array


@runtime_checkable
class Transform(Protocol):
    """Anything that maps a spectrogram to a spectrogram."""

    def __call__(self, spec: Array) -> Array: ...


class SpecAugment:
    """Mask contiguous frequency bands and time steps (Park et al., 2019).

    ``mask_value=None`` fills masked regions with the spectrogram mean, which
    keeps the global statistics roughly unchanged.
    """

    def __init__(
        self,
        freq_mask_param: int = 8,
        time_mask_param: int = 16,
        num_freq_masks: int = 1,
        num_time_masks: int = 1,
        mask_value: float | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.mask_value = mask_value
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> Array:
        spec = np.array(spec, dtype=np.float32, copy=True)
        n_mels, n_frames = spec.shape
        fill = self.mask_value if self.mask_value is not None else float(spec.mean())

        for _ in range(self.num_freq_masks):
            width = int(self.rng.integers(0, self.freq_mask_param + 1))
            if width == 0:
                continue
            start = int(self.rng.integers(0, max(1, n_mels - width + 1)))
            spec[start : start + width, :] = fill

        for _ in range(self.num_time_masks):
            width = int(self.rng.integers(0, self.time_mask_param + 1))
            if width == 0:
                continue
            start = int(self.rng.integers(0, max(1, n_frames - width + 1)))
            spec[:, start : start + width] = fill

        return spec
