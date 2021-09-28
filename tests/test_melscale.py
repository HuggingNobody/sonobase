import numpy as np
import pytest

from sonobase.features.melscale import hz_to_mel, mel_filterbank, mel_to_hz


def test_hz_mel_roundtrip():
    hz = np.array([0.0, 100.0, 440.0, 1000.0, 4000.0, 8000.0])
    back = mel_to_hz(hz_to_mel(hz))
    np.testing.assert_allclose(back, hz, rtol=1e-5, atol=1e-3)


def test_hz_to_mel_monotonic():
    hz = np.linspace(0, 8000, 200)
    mels = hz_to_mel(hz)
    assert np.all(np.diff(mels) > 0)


def test_htk_formula_reference():
    # 1000 Hz maps to ~1000 mel on the HTK scale by construction.
    assert hz_to_mel(1000.0, htk=True) == pytest.approx(1000.0, abs=1.0)


def test_filterbank_shape():
    fb = mel_filterbank(16000, 400, 64, 50.0, 8000.0)
    assert fb.shape == (64, 400 // 2 + 1)


def test_filterbank_nonnegative_and_triangular():
    fb = mel_filterbank(16000, 512, 40, 0.0, 8000.0)
    assert np.all(fb >= 0.0)
    # each filter has a single contiguous non-zero support (triangular)
    for row in fb:
        nz = np.flatnonzero(row)
        if nz.size:
            assert nz[-1] - nz[0] + 1 == nz.size


def test_filterbank_slaney_norm_differs_from_unnormed():
    a = mel_filterbank(16000, 512, 40, 0.0, 8000.0, norm="slaney")
    b = mel_filterbank(16000, 512, 40, 0.0, 8000.0, norm=None)
    assert not np.allclose(a, b)


def test_filterbank_rejects_bad_range():
    with pytest.raises(ValueError):
        mel_filterbank(16000, 400, 64, 8000.0, 50.0)
