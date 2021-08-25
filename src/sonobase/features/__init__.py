"""Audio feature extraction (STFT / log-mel spectrograms), implemented in NumPy.

The whole feature stack is dependency-light on purpose: it only needs NumPy so
that datasets can be prepared and unit-tested without PyTorch installed.
"""

from __future__ import annotations
