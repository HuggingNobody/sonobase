"""Patch-level masking strategies for masked spectrogram modelling.

A spectrogram of shape ``(n_mels, n_frames)`` is divided into a grid of
non-overlapping ``patch_freq x patch_time`` patches. A masking strategy marks a
subset of those patches; the masked-autoencoder then learns to reconstruct
them from the visible ones. Everything here is NumPy so it can drive both the
CLI ``mask-demo`` command and unit tests without PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sonobase._typing import Array
from sonobase.config import MaskConfig


def patch_grid_shape(
    spec_shape: tuple[int, ...], patch_freq: int, patch_time: int
) -> tuple[int, int]:
    """Return ``(n_freq_patches, n_time_patches)`` for a spectrogram shape."""
    freq, time = spec_shape[-2], spec_shape[-1]
    if freq % patch_freq != 0 or time % patch_time != 0:
        raise ValueError(
            f"spectrogram {freq}x{time} is not divisible by patch "
            f"{patch_freq}x{patch_time}; pad it first"
        )
    return freq // patch_freq, time // patch_time


def _masked_count(num_patches: int, mask_ratio: float) -> int:
    return int(round(mask_ratio * num_patches))


@dataclass
class MaskResult:
    """The outcome of applying a masking strategy to one spectrogram."""

    mask: Array  # (n_freq_patches, n_time_patches) bool, True == masked/removed
    grid: tuple[int, int]

    @property
    def num_patches(self) -> int:
        return int(self.mask.size)

    @property
    def num_masked(self) -> int:
        return int(self.mask.sum())

    @property
    def mask_ratio(self) -> float:
        return self.num_masked / self.num_patches

    @property
    def mask_indices(self) -> Array:
        """Flat (row-major) indices of masked patches."""
        return np.flatnonzero(self.mask.reshape(-1))

    @property
    def keep_indices(self) -> Array:
        """Flat (row-major) indices of visible patches."""
        return np.flatnonzero(~self.mask.reshape(-1))


class RandomPatchMask:
    """Mask a uniformly random subset of patches (the vanilla MAE strategy)."""

    def __init__(
        self,
        mask_ratio: float = 0.75,
        patch_freq: int = 16,
        patch_time: int = 16,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie in [0, 1)")
        self.mask_ratio = mask_ratio
        self.patch_freq = patch_freq
        self.patch_time = patch_time
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> MaskResult:
        grid = patch_grid_shape(spec.shape, self.patch_freq, self.patch_time)
        n = grid[0] * grid[1]
        k = _masked_count(n, self.mask_ratio)
        flat = np.zeros(n, dtype=bool)
        if k > 0:
            chosen = self.rng.choice(n, size=k, replace=False)
            flat[chosen] = True
        return MaskResult(mask=flat.reshape(grid), grid=grid)


class BlockMask:
    """Mask contiguous rectangular blocks of patches.

    Structured masking makes the reconstruction task harder than i.i.d. random
    masking because whole regions disappear at once. Blocks of a random size in
    ``[min_block, max_block]`` per side are placed until the target ratio is
    reached.
    """

    def __init__(
        self,
        mask_ratio: float = 0.6,
        patch_freq: int = 16,
        patch_time: int = 16,
        *,
        min_block: int = 3,
        max_block: int = 6,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie in [0, 1)")
        if min_block > max_block:
            raise ValueError("min_block must not exceed max_block")
        self.mask_ratio = mask_ratio
        self.patch_freq = patch_freq
        self.patch_time = patch_time
        self.min_block = min_block
        self.max_block = max_block
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> MaskResult:
        grid = patch_grid_shape(spec.shape, self.patch_freq, self.patch_time)
        nf, nt = grid
        target = _masked_count(nf * nt, self.mask_ratio)
        mask = np.zeros(grid, dtype=bool)
        # Cap the number of placements so we always terminate.
        for _ in range(4 * (nf * nt) + 1):
            if int(mask.sum()) >= target:
                break
            bf = int(self.rng.integers(self.min_block, self.max_block + 1))
            bt = int(self.rng.integers(self.min_block, self.max_block + 1))
            f0 = int(self.rng.integers(0, max(1, nf - bf + 1)))
            t0 = int(self.rng.integers(0, max(1, nt - bt + 1)))
            mask[f0 : f0 + bf, t0 : t0 + bt] = True
        return MaskResult(mask=mask, grid=grid)


class TimeFrequencyMask:
    """Mask whole patch rows (frequency bands) and columns (time steps).

    A coarse, SpecAugment-flavoured structured mask defined on the patch grid.
    """

    def __init__(
        self,
        mask_ratio: float = 0.5,
        patch_freq: int = 16,
        patch_time: int = 16,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie in [0, 1)")
        self.mask_ratio = mask_ratio
        self.patch_freq = patch_freq
        self.patch_time = patch_time
        self.rng = rng or np.random.default_rng()

    def __call__(self, spec: Array) -> MaskResult:
        grid = patch_grid_shape(spec.shape, self.patch_freq, self.patch_time)
        nf, nt = grid
        mask = np.zeros(grid, dtype=bool)
        # Split the budget between rows and columns.
        n_rows = int(self.rng.integers(0, nf + 1))
        rows = (
            self.rng.choice(nf, size=n_rows, replace=False) if n_rows else np.array([], dtype=int)
        )
        mask[rows, :] = True
        target = _masked_count(nf * nt, self.mask_ratio)
        cols_order = self.rng.permutation(nt)
        for c in cols_order:
            if int(mask.sum()) >= target:
                break
            mask[:, c] = True
        return MaskResult(mask=mask, grid=grid)


def build_masker(
    config: MaskConfig,
    *,
    rng: np.random.Generator | None = None,
) -> RandomPatchMask | BlockMask | TimeFrequencyMask:
    """Construct the masking strategy named by ``config.strategy``."""
    if config.strategy == "random":
        return RandomPatchMask(config.mask_ratio, config.patch_freq, config.patch_time, rng=rng)
    if config.strategy == "block":
        return BlockMask(
            config.mask_ratio,
            config.patch_freq,
            config.patch_time,
            min_block=config.min_block,
            max_block=config.max_block,
            rng=rng,
        )
    if config.strategy == "timefreq":
        return TimeFrequencyMask(config.mask_ratio, config.patch_freq, config.patch_time, rng=rng)
    raise ValueError(f"unknown masking strategy: {config.strategy!r}")  # pragma: no cover


__all__ = [
    "BlockMask",
    "MaskResult",
    "RandomPatchMask",
    "TimeFrequencyMask",
    "build_masker",
    "patch_grid_shape",
]
