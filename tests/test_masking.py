import numpy as np
import pytest

from sonobase.config import MaskConfig
from sonobase.masking import (
    BlockMask,
    RandomPatchMask,
    TimeFrequencyMask,
    build_masker,
    patch_grid_shape,
)


@pytest.fixture
def spec():
    # 64 mel x 96 frames -> 4 x 6 patch grid at 16x16
    return np.zeros((64, 96), dtype=np.float32)


def test_patch_grid_shape(spec):
    assert patch_grid_shape(spec.shape, 16, 16) == (4, 6)


def test_patch_grid_rejects_indivisible():
    with pytest.raises(ValueError):
        patch_grid_shape((64, 100), 16, 16)


def test_random_mask_ratio(spec):
    rng = np.random.default_rng(0)
    masker = RandomPatchMask(0.5, rng=rng)
    result = masker(spec)
    assert result.grid == (4, 6)
    assert result.num_masked == 12  # 0.5 * 24
    assert result.keep_indices.size + result.mask_indices.size == result.num_patches


def test_keep_and_mask_indices_disjoint(spec):
    result = RandomPatchMask(0.6, rng=np.random.default_rng(1))(spec)
    overlap = set(result.keep_indices.tolist()) & set(result.mask_indices.tolist())
    assert not overlap


def test_random_mask_is_reproducible(spec):
    a = RandomPatchMask(0.5, rng=np.random.default_rng(7))(spec)
    b = RandomPatchMask(0.5, rng=np.random.default_rng(7))(spec)
    np.testing.assert_array_equal(a.mask, b.mask)


def test_block_mask_reaches_ratio(spec):
    result = BlockMask(0.5, rng=np.random.default_rng(2))(spec)
    assert result.mask_ratio >= 0.5


def test_timefreq_mask_reaches_ratio(spec):
    result = TimeFrequencyMask(0.5, rng=np.random.default_rng(3))(spec)
    assert result.mask_ratio >= 0.5


def test_build_masker_dispatch(spec):
    for strategy in ("random", "block", "timefreq"):
        masker = build_masker(MaskConfig(strategy=strategy), rng=np.random.default_rng(0))
        assert masker(spec).grid == (4, 6)
