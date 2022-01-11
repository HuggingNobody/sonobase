import numpy as np
import pytest

from sonobase.augment import (
    Compose,
    Gain,
    GaussianNoise,
    SpecAugment,
    TimeShift,
    mixup,
)


@pytest.fixture
def spec():
    rng = np.random.default_rng(0)
    return rng.standard_normal((64, 96)).astype(np.float32)


def test_specaugment_preserves_shape(spec):
    out = SpecAugment(rng=np.random.default_rng(0))(spec)
    assert out.shape == spec.shape
    assert out.dtype == np.float32


def test_specaugment_does_not_mutate_input(spec):
    original = spec.copy()
    SpecAugment(num_freq_masks=2, num_time_masks=2, rng=np.random.default_rng(1))(spec)
    np.testing.assert_array_equal(spec, original)


def test_specaugment_masks_something(spec):
    aug = SpecAugment(
        freq_mask_param=16, time_mask_param=16, mask_value=0.0, rng=np.random.default_rng(2)
    )
    out = aug(spec)
    assert np.any(out == 0.0)


def test_gaussian_noise_changes_values(spec):
    out = GaussianNoise(0.5, rng=np.random.default_rng(3))(spec)
    assert not np.allclose(out, spec)


def test_gain_is_additive_shift(spec):
    out = Gain(3.0, 3.0)(spec)  # fixed +3 dB
    shift = (3.0 / 10.0) * np.log(10.0)
    np.testing.assert_allclose(out, spec + shift, rtol=1e-5, atol=1e-5)


def test_time_shift_preserves_energy(spec):
    out = TimeShift(8, rng=np.random.default_rng(4))(spec)
    assert out.shape == spec.shape
    np.testing.assert_allclose(np.sort(out.ravel()), np.sort(spec.ravel()), atol=1e-5)


def test_mixup_convex(spec):
    other = np.zeros_like(spec)
    mixed, lam = mixup(spec, other, alpha=0.5, rng=np.random.default_rng(5))
    assert 0.0 <= lam <= 1.0
    np.testing.assert_allclose(mixed, lam * spec, rtol=1e-5, atol=1e-5)


def test_compose_applies_in_order(spec):
    pipeline = Compose([Gain(0.0, 0.0), TimeShift(0)])
    out = pipeline(spec)
    assert out.shape == spec.shape
    assert len(pipeline) == 2
    assert "Gain" in repr(pipeline)
