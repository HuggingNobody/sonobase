import numpy as np
import pytest

from sonobase.losses import info_nce, masked_reconstruction_loss, nt_xent


def test_info_nce_single_pair_is_zero():
    # With one positive pair there are no negatives, so the loss is exactly 0.
    z = np.array([[1.0, 0.0]])
    assert info_nce(z, z, temperature=0.1) == pytest.approx(0.0, abs=1e-9)


def test_info_nce_aligned_beats_misaligned():
    rng = np.random.default_rng(0)
    view = rng.standard_normal((16, 32))
    aligned = info_nce(view, view.copy())
    misaligned = info_nce(view, rng.standard_normal((16, 32)))
    assert aligned < misaligned


def test_info_nce_alias():
    z = np.random.default_rng(1).standard_normal((8, 4))
    assert nt_xent(z, z) == info_nce(z, z)


def test_info_nce_rejects_bad_temperature():
    z = np.zeros((2, 2))
    with pytest.raises(ValueError):
        info_nce(z, z, temperature=0.0)


def test_masked_reconstruction_perfect():
    x = np.random.default_rng(2).standard_normal((4, 8))
    mask = np.array([True, False, True, False])
    assert masked_reconstruction_loss(x, x, mask) == pytest.approx(0.0)


def test_masked_reconstruction_only_counts_masked():
    pred = np.zeros((2, 4))
    target = np.ones((2, 4))
    # only the first patch is masked -> loss is mean((0-1)^2) = 1
    loss = masked_reconstruction_loss(pred, target, np.array([True, False]))
    assert loss == pytest.approx(1.0)


def test_masked_reconstruction_empty_mask():
    x = np.ones((3, 5))
    assert masked_reconstruction_loss(x, np.zeros_like(x), np.zeros(3, dtype=bool)) == 0.0
