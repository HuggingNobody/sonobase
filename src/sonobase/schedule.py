"""Learning-rate schedules.

A linear warm-up followed by cosine decay is the de-facto standard for
transformer pretraining. Implemented in pure Python so it can be unit-tested
and used to drive either a NumPy or a PyTorch optimiser.
"""

from __future__ import annotations

import math


def warmup_cosine(
    step: int,
    warmup_steps: int,
    max_steps: int,
    base_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Learning rate at ``step`` for a warm-up + cosine-decay schedule."""
    if step < 0:
        raise ValueError("step must be non-negative")
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


class WarmupCosineSchedule:
    """Callable wrapper around :func:`warmup_cosine`."""

    def __init__(
        self,
        base_lr: float,
        warmup_steps: int,
        max_steps: int,
        min_lr: float = 0.0,
    ) -> None:
        if warmup_steps > max_steps:
            raise ValueError("warmup_steps cannot exceed max_steps")
        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr

    def value(self, step: int) -> float:
        return warmup_cosine(
            step, self.warmup_steps, self.max_steps, self.base_lr, self.min_lr
        )

    def __call__(self, step: int) -> float:
        return self.value(step)


__all__ = ["WarmupCosineSchedule", "warmup_cosine"]
