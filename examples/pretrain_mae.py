"""Tiny masked-spectrogram (MAE) pretraining run on synthetic audio.

Runs on CPU in a few seconds -- it exists to show how the pieces fit together
(feature extractor -> model -> Trainer), not to train a useful model. Swap the
synthetic clips for a real :class:`~sonobase.data.dataset.SpectrogramDataset` to
train for real.

Usage::

    python examples/pretrain_mae.py
"""

from __future__ import annotations

import numpy as np
import torch

from sonobase.config import TrainConfig
from sonobase.features import LogMelSpectrogram
from sonobase.models import MaskedSpectrogramAutoencoder
from sonobase.train import Trainer, mae_loss
from sonobase.utils import seed_everything


def make_clips(feature: LogMelSpectrogram, n: int = 16, frames: int = 96) -> torch.Tensor:
    sr = feature.config.sample_rate
    t = np.arange(sr, dtype=np.float32) / sr
    specs = []
    for freq in np.linspace(200.0, 2000.0, n):
        tone = (0.5 * np.sin(2 * np.pi * float(freq) * t)).astype(np.float32)
        specs.append(feature(tone)[:, :frames])
    return torch.from_numpy(np.stack(specs).astype(np.float32))


def main() -> None:
    seed_everything(0)
    feature = LogMelSpectrogram()
    data = make_clips(feature)

    model = MaskedSpectrogramAutoencoder(mask_ratio=0.75)
    trainer = Trainer(
        model,
        TrainConfig(max_steps=20, warmup_steps=2, log_every=5),
        mae_loss,
    )

    def batches():
        for _ in range(20):
            idx = torch.randint(0, data.shape[0], (8,))
            yield data[idx]

    history = trainer.fit(batches())
    print(f"start loss {history[0]:.4f} -> end loss {history[-1]:.4f}")


if __name__ == "__main__":
    main()
