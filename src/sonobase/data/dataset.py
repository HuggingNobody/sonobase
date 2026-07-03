"""Spectrogram datasets backed by waveforms or a manifest."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sonobase._typing import Array, PathLike
from sonobase.augment import Transform
from sonobase.data.manifest import ManifestEntry
from sonobase.features.logmel import LogMelSpectrogram
from sonobase.utils.io import read_wav


class SpectrogramDataset:
    """Turn a list of clips into fixed-size log-mel spectrograms.

    ``sources`` is a sequence of either raw waveform arrays or
    :class:`~sonobase.data.manifest.ManifestEntry` objects (whose ``path`` is
    read via the standard-library WAV reader). When ``num_frames`` is set, each
    spectrogram is randomly cropped (if longer) or zero-padded (if shorter) to
    that length, which is what the batched training loops expect.
    """

    def __init__(
        self,
        sources: Sequence[Array | ManifestEntry],
        *,
        feature: LogMelSpectrogram | None = None,
        augment: Transform | None = None,
        num_frames: int | None = None,
        root: PathLike | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.sources = list(sources)
        self.feature = feature or LogMelSpectrogram()
        self.augment = augment
        self.num_frames = num_frames
        self.root = Path(root) if root is not None else None
        self.rng = rng or np.random.default_rng()

    def __len__(self) -> int:
        return len(self.sources)

    def _waveform(self, source: Array | ManifestEntry) -> Array:
        if isinstance(source, ManifestEntry):
            path: PathLike = source.path
            if self.root is not None:
                path = self.root / source.path
            waveform, _ = read_wav(path)
            return waveform
        return np.asarray(source, dtype=np.float32)

    def _fit_length(self, spec: Array, num_frames: int) -> Array:
        n = spec.shape[1]
        if n == num_frames:
            return spec
        if n > num_frames:
            start = int(self.rng.integers(0, n - num_frames + 1))
            return spec[:, start : start + num_frames]
        return np.pad(spec, ((0, 0), (0, num_frames - n)), mode="constant")

    def __getitem__(self, index: int) -> Array:
        spec = self.feature(self._waveform(self.sources[index]))
        if self.num_frames is not None:
            spec = self._fit_length(spec, self.num_frames)
        if self.augment is not None:
            spec = self.augment(spec)
        return spec.astype(np.float32)


__all__ = ["SpectrogramDataset"]
