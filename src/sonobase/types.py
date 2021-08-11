"""Common type aliases shared across the package.

Keeping these in one place makes the numpy-facing signatures short and
consistent. ``Array`` is intentionally loose (a plain ``np.ndarray``) because
sonobase mixes ``float32`` feature tensors with integer index arrays returned
by the masking utilities.
"""

from __future__ import annotations

import os
from typing import Union

import numpy as np

Array = np.ndarray
"""A NumPy array. Feature arrays are ``float32`` unless stated otherwise."""

PathLike = Union[str, "os.PathLike[str]"]
"""Anything that names a filesystem path."""

__all__ = ["Array", "PathLike"]
