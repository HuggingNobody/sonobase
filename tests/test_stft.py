import numpy as np
import pytest

from sonobase.features.stft import (
    frame_signal,
    hann_window,
    magnitude_spectrogram,
    stft,
)


def test_hann_window_shape_and_bounds():
    w = hann_window(400)
    assert w.shape == (400,)
    assert w.min() >= 0.0
    assert w.max() <= 1.0
    # periodic Hann starts at 0
    assert w[0] == pytest.approx(0.0, abs=1e-6)


def test_frame_signal_shapes():
    sig = np.arange(16000, dtype=np.float32)
    frames = frame_signal(sig, frame_length=400, hop_length=160, center=True)
    assert frames.shape[1] == 400
    # centred framing gives roughly len / hop frames
    assert frames.shape[0] == pytest.approx(16000 // 160, abs=2)


def test_frame_signal_rejects_2d():
    with pytest.raises(ValueError):
        frame_signal(np.zeros((2, 10), dtype=np.float32), 4, 2)


def test_frame_signal_handles_short_input():
    # signal much shorter than one frame should still yield a full frame
    short = np.ones(50, dtype=np.float32)
    frames = frame_signal(short, frame_length=400, hop_length=160, center=True)
    assert frames.shape[1] == 400
    assert frames.shape[0] >= 1


def test_stft_handles_short_input():
    spec = stft(np.ones(10, dtype=np.float32), n_fft=400, hop_length=160)
    assert spec.shape[0] == 201
    assert np.all(np.isfinite(spec))


def test_stft_frequency_bins():
    sig = np.random.default_rng(0).standard_normal(4000).astype(np.float32)
    spec = stft(sig, n_fft=400, hop_length=160)
    assert spec.shape[0] == 400 // 2 + 1
    assert np.iscomplexobj(spec)


def test_stft_detects_pure_tone():
    sr, n_fft = 16000, 512
    freq = 1000.0
    t = np.arange(sr, dtype=np.float32) / sr
    tone = np.sin(2 * np.pi * freq * t).astype(np.float32)
    power = magnitude_spectrogram(tone, n_fft=n_fft, hop_length=256, power=2.0)
    avg = power.mean(axis=1)
    peak_bin = int(np.argmax(avg))
    expected_bin = round(freq / (sr / n_fft))
    assert abs(peak_bin - expected_bin) <= 1


def test_magnitude_power_relationship():
    sig = np.random.default_rng(1).standard_normal(2000).astype(np.float32)
    mag = magnitude_spectrogram(sig, 256, 128, power=1.0)
    pw = magnitude_spectrogram(sig, 256, 128, power=2.0)
    np.testing.assert_allclose(pw, mag**2, rtol=1e-4, atol=1e-4)
