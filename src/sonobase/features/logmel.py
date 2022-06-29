"""Log-mel spectrogram extractor.

:class:`LogMelSpectrogram` bundles a :class:`~sonobase.config.FeatureConfig`
with a pre-computed Hann window and mel filterbank, so that repeated calls over
a dataset avoid rebuilding them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sonobase._typing import Array
from sonobase.config import FeatureConfig
from sonobase.features.melscale import mel_filterbank
from sonobase.features.stft import hann_window, magnitude_spectrogram


class LogMelSpectrogram:
    """Callable that turns a 1-D waveform into a ``(n_mels, n_frames)`` log-mel."""

    def __init__(self, config: FeatureConfig | None = None, **overrides: object) -> None:
        config = config or FeatureConfig()
        if overrides:
            config = replace(config, **overrides)  # type: ignore[arg-type]
        self.config = config
        self._window = hann_window(config.win_length)
        self._filterbank = mel_filterbank(
            config.sample_rate,
            config.n_fft,
            config.n_mels,
            config.f_min,
            config.f_max,
        )

    @property
    def n_mels(self) -> int:
        return self.config.n_mels

    @property
    def filterbank(self) -> Array:
        return self._filterbank

    def power_spectrogram(self, signal: Array) -> Array:
        cfg = self.config
        return magnitude_spectrogram(
            signal,
            cfg.n_fft,
            cfg.hop_length,
            cfg.win_length,
            power=cfg.power,
            center=cfg.center,
            window=self._window,
        )

    def __call__(self, signal: Array) -> Array:
        power = self.power_spectrogram(signal)
        mel = self._filterbank @ power
        log_mel = np.log(mel + self.config.log_offset)
        return log_mel.astype(np.float32)

    def __repr__(self) -> str:
        cfg = self.config
        return (
            f"LogMelSpectrogram(sample_rate={cfg.sample_rate}, n_fft={cfg.n_fft}, "
            f"hop_length={cfg.hop_length}, n_mels={cfg.n_mels})"
        )
