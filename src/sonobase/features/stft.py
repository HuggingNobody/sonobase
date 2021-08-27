"""Short-time Fourier transform building blocks (NumPy)."""

from __future__ import annotations

import numpy as np

from sonobase.types import Array


def hann_window(win_length: int) -> Array:
    """Periodic Hann window, matching the convention used by most audio tools.

    The *periodic* (rather than symmetric) form divides by ``win_length`` and is
    the right choice for spectral analysis with overlap-add.
    """

    if win_length < 1:
        raise ValueError("win_length must be positive")
    if win_length == 1:
        return np.ones(1, dtype=np.float32)
    n = np.arange(win_length, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)


def frame_signal(
    signal: Array,
    frame_length: int,
    hop_length: int,
    *,
    center: bool = True,
    pad_mode: str = "reflect",
) -> Array:
    """Slice a 1-D signal into overlapping frames.

    Returns an array of shape ``(n_frames, frame_length)``. When ``center`` is
    true the signal is padded by ``frame_length // 2`` on both sides so that the
    t-th frame is centred on sample ``t * hop_length``.
    """

    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("expected a 1-D signal")
    if hop_length < 1:
        raise ValueError("hop_length must be positive")
    if center:
        signal = np.pad(signal, frame_length // 2, mode=pad_mode)
    windows = np.lib.stride_tricks.sliding_window_view(signal, frame_length)
    return np.ascontiguousarray(windows[::hop_length])
