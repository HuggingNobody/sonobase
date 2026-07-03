"""Lightweight IO helpers.

WAV reading/writing uses only the standard library ``wave`` module so the core
package does not depend on ``soundfile`` or ``librosa``. Arrays are persisted
with NumPy's ``.npy`` format.
"""

from __future__ import annotations

import wave

import numpy as np

from sonobase._typing import Array, PathLike


def read_wav(path: PathLike) -> tuple[Array, int]:
    """Read a PCM WAV file into a mono ``float32`` array in ``[-1, 1]``.

    Multi-channel audio is down-mixed to mono by averaging the channels.
    Returns ``(signal, sample_rate)``.
    """

    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 1:  # 8-bit PCM is unsigned, centred at 128
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data.astype(np.float32), sample_rate


def write_wav(path: PathLike, signal: Array, sample_rate: int) -> None:
    """Write a mono ``float32`` signal to a 16-bit PCM WAV file."""

    clipped = np.clip(np.asarray(signal, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def save_array(path: PathLike, array: Array) -> None:
    """Persist an array to ``path`` in NumPy ``.npy`` format."""
    np.save(str(path), np.asarray(array))


def load_array(path: PathLike) -> Array:
    """Load an array previously written by :func:`save_array`."""
    return np.load(str(path))
