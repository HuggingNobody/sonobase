"""A small, framework-free pretraining loop.

Deliberately minimal (no Lightning/Hydra): it wires a model, an AdamW optimizer
and a warm-up + cosine LR schedule, then steps over an iterable of batches. The
per-batch loss is produced by a ``compute_loss(model, batch)`` callable so the
same loop drives both the MAE and contrastive objectives.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from sonobase.config import TrainConfig
from sonobase.schedule import WarmupCosineSchedule
from sonobase.train.optim import build_optimizer

Batch = Any
LossFn = Callable[[torch.nn.Module, Batch], torch.Tensor]


def _to_device(batch: Batch, device: str) -> Batch:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(b, device) for b in batch)
    return batch


def mae_loss(model: torch.nn.Module, batch: Batch) -> torch.Tensor:
    """``compute_loss`` for the masked autoencoder (batch = spectrograms)."""
    return model(batch)["loss"]


def contrastive_loss(model: torch.nn.Module, batch: Batch) -> torch.Tensor:
    """``compute_loss`` for contrastive training (batch = ``(view1, view2)``)."""
    view1, view2 = batch
    return model(view1, view2)["loss"]


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainConfig,
        compute_loss: LossFn,
    ) -> None:
        self.config = config
        self.device = config.device
        self.model = model.to(self.device)
        self.compute_loss = compute_loss
        self.optimizer = build_optimizer(self.model, config)
        self.schedule = WarmupCosineSchedule(config.lr, config.warmup_steps, config.max_steps)
        self.step = 0
        self.history: list[float] = []

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def train_step(self, batch: Batch) -> float:
        self.model.train()
        self._set_lr(self.schedule(self.step))
        batch = _to_device(batch, self.device)
        self.optimizer.zero_grad()
        loss = self.compute_loss(self.model, batch)
        loss.backward()
        if self.config.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.step += 1
        value = float(loss.detach())
        self.history.append(value)
        return value

    def fit(self, batches: Iterable[Batch]) -> list[float]:
        for batch in batches:
            if self.step >= self.config.max_steps:
                break
            loss = self.train_step(batch)
            if self.config.log_every and self.step % self.config.log_every == 0:
                print(f"step {self.step:>6} | loss {loss:.4f} | lr {self.schedule(self.step):.2e}")
        return self.history

    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )


__all__ = ["Trainer", "contrastive_loss", "mae_loss"]
