"""Shared pytest fixtures."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def spec_batch():
    """A ``(B, n_mels, frames)`` batch with dims divisible by the 16x16 patch."""
    generator = np.random.default_rng(0)
    return generator.standard_normal((4, 64, 96)).astype(np.float32)


@pytest.fixture
def tiny_model_kwargs():
    """Small model dims that keep the torch tests fast on CPU."""
    return dict(embed_dim=64, depth=2, num_heads=4)
