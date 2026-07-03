"""Self-supervised loss functions (NumPy reference implementations).

These pure-NumPy versions document the exact maths and are unit-tested against
hand-computed values. The PyTorch models under ``sonobase.models`` implement the
same objectives with autograd-friendly tensor ops.
"""

from __future__ import annotations

import numpy as np

from sonobase.types import Array


def _l2_normalize(x: Array, axis: int = -1, eps: float = 1e-8) -> Array:
    norm = np.sqrt((x * x).sum(axis=axis, keepdims=True))
    return x / np.maximum(norm, eps)


def _logsumexp(x: Array, axis: int) -> Array:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def info_nce(z1: Array, z2: Array, temperature: float = 0.2) -> float:
    """NT-Xent / InfoNCE loss for a batch of positive pairs (SimCLR).

    ``z1`` and ``z2`` are ``(batch, dim)`` embeddings of two augmented views.
    Views are L2-normalised, all ``2*batch`` samples form the contrastive set,
    and each sample's positive is its counterpart view. Returns the mean loss.
    """

    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    z1 = _l2_normalize(np.asarray(z1, dtype=np.float64))
    z2 = _l2_normalize(np.asarray(z2, dtype=np.float64))
    if z1.shape != z2.shape:
        raise ValueError("z1 and z2 must have the same shape")

    batch = z1.shape[0]
    z = np.concatenate([z1, z2], axis=0)  # (2B, D)
    sim = (z @ z.T) / temperature
    np.fill_diagonal(sim, -np.inf)  # exclude self-similarity

    targets = np.concatenate([np.arange(batch) + batch, np.arange(batch)])
    log_prob = sim[np.arange(2 * batch), targets] - _logsumexp(sim, axis=1)
    return float(-log_prob.mean())


# SimCLR's NT-Xent is the same objective under a different name.
nt_xent = info_nce
