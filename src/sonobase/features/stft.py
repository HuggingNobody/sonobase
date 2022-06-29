"""Short-time Fourier transform building blocks (NumPy)."""

from __future__ import annotations

import numpy as np

from sonobase._typing import Array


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
        pad = frame_length // 2
        # ``reflect`` padding needs at least ``pad + 1`` samples; for very short
        # clips fall back to zero padding instead of erroring out.
        mode = pad_mode if signal.shape[0] > pad else "constant"
        signal = np.pad(signal, pad, mode=mode)  # type: ignore[call-overload]
    # Guarantee at least one full frame even for tiny inputs.
    if signal.shape[0] < frame_length:
        signal = np.pad(signal, (0, frame_length - signal.shape[0]), mode="constant")
    windows = np.lib.stride_tricks.sliding_window_view(signal, frame_length)
    return np.ascontiguousarray(windows[::hop_length])


def stft(
    signal: Array,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    *,
    center: bool = True,
    window: Array | None = None,
    pad_mode: str = "reflect",
) -> Array:
    """Compute the complex STFT.

    Returns an array of shape ``(n_freq, n_frames)`` where
    ``n_freq = n_fft // 2 + 1``. A ``win_length`` shorter than ``n_fft`` is
    zero-padded and centred inside the analysis frame, matching librosa.
    """

    win_length = win_length or n_fft
    if win_length > n_fft:
        raise ValueError("win_length must not exceed n_fft")
    if window is None:
        window = hann_window(win_length)
    else:
        window = np.asarray(window, dtype=np.float32)
        if window.shape != (win_length,):
            raise ValueError("window length must equal win_length")
    if win_length < n_fft:
        pad_left = (n_fft - win_length) // 2
        pad_right = n_fft - win_length - pad_left
        window = np.pad(window, (pad_left, pad_right))

    frames = frame_signal(signal, n_fft, hop_length, center=center, pad_mode=pad_mode)
    frames = frames * window[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    return spec.T.astype(np.complex64)


def magnitude_spectrogram(
    signal: Array,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    *,
    power: float = 1.0,
    center: bool = True,
    window: Array | None = None,
) -> Array:
    """STFT magnitude (``power=1``) or power (``power=2``) spectrogram."""

    spec = stft(signal, n_fft, hop_length, win_length, center=center, window=window)
    mag = np.abs(spec).astype(np.float32)
    if power != 1.0:
        mag = mag**power
    return mag
