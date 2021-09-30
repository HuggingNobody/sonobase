"""Audio feature extraction (STFT / log-mel spectrograms), implemented in NumPy.

The whole feature stack is dependency-light on purpose: it only needs NumPy so
that datasets can be prepared and unit-tested without PyTorch installed.
"""

from __future__ import annotations

from sonobase.features.logmel import LogMelSpectrogram
from sonobase.features.melscale import hz_to_mel, mel_filterbank, mel_to_hz
from sonobase.features.stft import (
    frame_signal,
    hann_window,
    magnitude_spectrogram,
    stft,
)

__all__ = [
    "LogMelSpectrogram",
    "frame_signal",
    "hann_window",
    "hz_to_mel",
    "magnitude_spectrogram",
    "mel_filterbank",
    "mel_to_hz",
    "stft",
]
