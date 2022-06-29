"""Mel-frequency scale conversions and triangular filterbanks (NumPy).

Implements the Slaney mel scale by default (as used by librosa/HTK's Auditory
Toolbox); ``htk=True`` switches to the O'Shaughnessy log formula.
"""

from __future__ import annotations

import numpy as np

from sonobase._typing import Array

# Slaney mel-scale break-point constants.
_F_SP = 200.0 / 3.0
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = np.log(6.4) / 27.0


def hz_to_mel(frequencies: Array | float, *, htk: bool = False) -> Array:
    """Convert frequencies in Hz to the mel scale."""
    freqs = np.asarray(frequencies, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + freqs / 700.0)
    mels = freqs / _F_SP
    log_region = freqs >= _MIN_LOG_HZ
    mels = np.where(
        log_region,
        _MIN_LOG_MEL + np.log(np.maximum(freqs, _MIN_LOG_HZ) / _MIN_LOG_HZ) / _LOGSTEP,
        mels,
    )
    return mels


def mel_to_hz(mels: Array | float, *, htk: bool = False) -> Array:
    """Convert mel-scale values back to Hz (inverse of :func:`hz_to_mel`)."""
    mels = np.asarray(mels, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    freqs = _F_SP * mels
    log_region = mels >= _MIN_LOG_MEL
    freqs = np.where(
        log_region,
        _MIN_LOG_HZ * np.exp(_LOGSTEP * (mels - _MIN_LOG_MEL)),
        freqs,
    )
    return freqs


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
    *,
    htk: bool = False,
    norm: str | None = "slaney",
) -> Array:
    """Build a ``(n_mels, n_freq)`` triangular mel filterbank.

    Each row is a triangular filter spanning three adjacent mel points. With
    ``norm="slaney"`` filters are area-normalised so that wide (high-frequency)
    filters do not dominate the projected energy.
    """

    if f_max is None:
        f_max = sample_rate / 2.0
    if not 0.0 <= f_min < f_max:
        raise ValueError("require 0 <= f_min < f_max")

    n_freq = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freq)

    mel_points = np.linspace(hz_to_mel(f_min, htk=htk), hz_to_mel(f_max, htk=htk), n_mels + 2)
    hz_points = mel_to_hz(mel_points, htk=htk)

    fb = np.zeros((n_mels, n_freq), dtype=np.float64)
    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))

    if norm == "slaney":
        enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
        fb *= enorm[:, None]

    return fb.astype(np.float32)
