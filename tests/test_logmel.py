import numpy as np
import pytest

from sonobase import LogMelSpectrogram
from sonobase.config import FeatureConfig


@pytest.fixture
def tone():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    return np.sin(2 * np.pi * 440.0 * t).astype(np.float32)


def test_logmel_output_shape(tone):
    extractor = LogMelSpectrogram(FeatureConfig(n_mels=64))
    feats = extractor(tone)
    assert feats.shape[0] == 64
    assert feats.dtype == np.float32
    assert feats.ndim == 2


def test_logmel_overrides(tone):
    extractor = LogMelSpectrogram(n_mels=40, hop_length=200)
    assert extractor.n_mels == 40
    assert extractor.config.hop_length == 200
    feats = extractor(tone)
    assert feats.shape[0] == 40


def test_logmel_is_finite(tone):
    feats = LogMelSpectrogram()(tone)
    assert np.all(np.isfinite(feats))


def test_logmel_filterbank_cached():
    extractor = LogMelSpectrogram()
    assert extractor.filterbank is extractor.filterbank


def test_silence_maps_to_floor():
    extractor = LogMelSpectrogram(FeatureConfig(log_offset=1e-6))
    silence = np.zeros(8000, dtype=np.float32)
    feats = extractor(silence)
    expected = np.log(1e-6)
    np.testing.assert_allclose(feats, expected, atol=1e-3)
