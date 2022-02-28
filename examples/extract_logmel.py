"""Extract a log-mel spectrogram from a WAV file (or a synthetic tone).

Usage::

    python examples/extract_logmel.py [path/to/audio.wav]

With no argument it falls back to a 1-second 440 Hz tone so the example runs
anywhere. Only depends on the NumPy core -- no PyTorch needed.
"""

from __future__ import annotations

import sys

import numpy as np

from sonobase import LogMelSpectrogram
from sonobase.utils.io import read_wav


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    extractor = LogMelSpectrogram()

    if argv:
        signal, sr = read_wav(argv[0])
        print(f"loaded {argv[0]}: {len(signal)} samples @ {sr} Hz")
    else:
        sr = extractor.config.sample_rate
        t = np.arange(sr, dtype=np.float32) / sr
        signal = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        print("no input given; using a 1s 440 Hz tone")

    feats = extractor(signal)
    print("log-mel shape:", feats.shape)
    print(f"value range: [{feats.min():.2f}, {feats.max():.2f}]")


if __name__ == "__main__":
    main()
