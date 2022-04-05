"""Tiny contrastive (NT-Xent) pretraining run on synthetic audio.

Two augmented views of each clip are pushed together while other clips in the
batch act as negatives. Like ``pretrain_mae.py`` this is a wiring demo that runs
on CPU in seconds.

Usage::

    python examples/pretrain_contrastive.py
"""

from __future__ import annotations

import numpy as np
import torch

from sonobase.augment import Compose, GaussianNoise, SpecAugment
from sonobase.config import TrainConfig
from sonobase.features import LogMelSpectrogram
from sonobase.models import ContrastiveAudioModel
from sonobase.train import Trainer, contrastive_loss
from sonobase.utils import seed_everything


def make_clips(feature: LogMelSpectrogram, n: int = 16, frames: int = 96) -> np.ndarray:
    sr = feature.config.sample_rate
    t = np.arange(sr, dtype=np.float32) / sr
    specs = []
    for freq in np.linspace(200.0, 2000.0, n):
        tone = (0.5 * np.sin(2 * np.pi * float(freq) * t)).astype(np.float32)
        specs.append(feature(tone)[:, :frames])
    return np.stack(specs).astype(np.float32)


def main() -> None:
    seed_everything(0)
    feature = LogMelSpectrogram()
    data = make_clips(feature)
    rng = np.random.default_rng(0)
    augment = Compose([SpecAugment(rng=rng), GaussianNoise(0.1, rng=rng)])

    model = ContrastiveAudioModel(temperature=0.2)
    trainer = Trainer(
        model,
        TrainConfig(max_steps=20, warmup_steps=2, log_every=5),
        contrastive_loss,
    )

    def view(batch: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.stack([augment(s) for s in batch]).astype(np.float32))

    def batches():
        for _ in range(20):
            idx = np.random.default_rng().integers(0, data.shape[0], size=8)
            batch = data[idx]
            yield view(batch), view(batch)

    history = trainer.fit(batches())
    print(f"start loss {history[0]:.4f} -> end loss {history[-1]:.4f}")


if __name__ == "__main__":
    main()
