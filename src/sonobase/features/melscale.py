"""Mel-frequency scale conversions and triangular filterbanks (NumPy).

Implements the Slaney mel scale by default (as used by librosa/HTK's Auditory
Toolbox); ``htk=True`` switches to the O'Shaughnessy log formula.
"""

from __future__ import annotations

import numpy as np

from sonobase.types import Array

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
