import numpy as np

from sonobase.augment import SpecAugment
from sonobase.data.dataset import SpectrogramDataset
from sonobase.data.manifest import ManifestEntry
from sonobase.features.logmel import LogMelSpectrogram
from sonobase.utils.io import write_wav


def _tone(freq=440.0, seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_dataset_from_waveforms():
    ds = SpectrogramDataset([_tone(), _tone(880.0)], num_frames=64)
    assert len(ds) == 2
    item = ds[0]
    assert item.shape == (64, 64)  # default n_mels=64, cropped to 64 frames


def test_dataset_pads_short_clips():
    short = _tone(seconds=0.1)  # fewer than 200 frames
    ds = SpectrogramDataset([short], num_frames=200)
    assert ds[0].shape[1] == 200


def test_dataset_reads_manifest(tmp_path):
    write_wav(tmp_path / "clip.wav", _tone(), 16000)
    ds = SpectrogramDataset(
        [ManifestEntry(path="clip.wav")],
        root=tmp_path,
        num_frames=32,
    )
    assert ds[0].shape == (64, 32)


def test_dataset_applies_augment():
    aug = SpecAugment(mask_value=0.0, freq_mask_param=20, rng=np.random.default_rng(0))
    ds = SpectrogramDataset([_tone()], num_frames=64, augment=aug)
    assert np.any(ds[0] == 0.0)


def test_dataset_uses_custom_feature():
    feat = LogMelSpectrogram(n_mels=32)
    ds = SpectrogramDataset([_tone()], feature=feat, num_frames=48)
    assert ds[0].shape == (32, 48)
