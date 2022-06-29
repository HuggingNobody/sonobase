"""Spectrogram augmentations for contrastive / BYOL-style pretraining.

Transforms operate on a ``(n_mels, n_frames)`` log-mel spectrogram and return a
new array (inputs are never modified in place). Each transform owns a NumPy
``Generator`` so that pipelines are reproducible when seeded.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from sonobase._typing import Array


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


class GaussianNoise:
    """Add zero-mean Gaussian noise in the log-mel domain."""

    def __init__(self, std: float = 0.1, *, rng: np.random.Generator | None = None) -> None:
        if std < 0.0:
            raise ValueError("std must be non-negative")
        self.std = std
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> Array:
        spec = np.asarray(spec, dtype=np.float32)
        noise = self.rng.normal(0.0, self.std, size=spec.shape)
        return (spec + noise).astype(np.float32)


class Gain:
    """Apply a random gain, sampled in decibels.

    A dB change of the underlying power spectrum is an additive shift in the
    (natural-)log-mel domain, hence the ``ln(10) / 10`` factor.
    """

    def __init__(
        self,
        min_db: float = -6.0,
        max_db: float = 6.0,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if min_db > max_db:
            raise ValueError("min_db must not exceed max_db")
        self.min_db = min_db
        self.max_db = max_db
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> Array:
        db = float(self.rng.uniform(self.min_db, self.max_db))
        shift = (db / 10.0) * np.log(10.0)
        return (np.asarray(spec, dtype=np.float32) + shift).astype(np.float32)


class TimeShift:
    """Circularly shift the spectrogram along the time axis."""

    def __init__(self, max_shift: int = 16, *, rng: np.random.Generator | None = None) -> None:
        self.max_shift = max_shift
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> Array:
        shift = int(self.rng.integers(-self.max_shift, self.max_shift + 1))
        return np.roll(np.asarray(spec, dtype=np.float32), shift, axis=1)


def mixup(
    spec_a: Array,
    spec_b: Array,
    alpha: float = 0.2,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[Array, float]:
    """Convex combination of two spectrograms; returns ``(mixed, lambda)``."""
    rng = rng or np.random.default_rng()
    lam = float(rng.beta(alpha, alpha)) if alpha > 0.0 else 1.0
    lam = min(1.0, max(0.0, lam))  # guard against degenerate alpha
    mixed = lam * np.asarray(spec_a, dtype=np.float32) + (1.0 - lam) * np.asarray(
        spec_b, dtype=np.float32
    )
    return mixed.astype(np.float32), lam


class Compose:
    """Apply a sequence of transforms left to right."""

    def __init__(self, transforms: list[Transform]) -> None:
        self.transforms = list(transforms)

    def __call__(self, spec: Array) -> Array:
        for transform in self.transforms:
            spec = transform(spec)
        return spec

    def __len__(self) -> int:
        return len(self.transforms)

    def __repr__(self) -> str:
        inner = ", ".join(type(t).__name__ for t in self.transforms)
        return f"Compose([{inner}])"


__all__ = [
    "Compose",
    "Gain",
    "GaussianNoise",
    "SpecAugment",
    "TimeShift",
    "Transform",
    "mixup",
]
