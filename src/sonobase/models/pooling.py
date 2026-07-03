"""Sequence pooling heads that turn token sequences into a single embedding."""

from __future__ import annotations

import torch
from torch import nn


class MeanPool(nn.Module):
    """Average over the token axis (ignoring any leading CLS token via ``offset``)."""

    def __init__(self, offset: int = 0) -> None:
        super().__init__()
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.offset :].mean(dim=1)


class ClsPool(nn.Module):
    """Take the first (CLS) token."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0]


class AttentivePool(nn.Module):
    """Learnable additive-attention pooling over tokens."""

    def __init__(self, dim: int, offset: int = 0) -> None:
        super().__init__()
        self.offset = offset
        self.score = nn.Sequential(nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, self.offset :]
        weights = self.score(x).softmax(dim=1)  # (B, N, 1)
        return (weights * x).sum(dim=1)


def build_pool(kind: str, dim: int, *, has_cls: bool = False) -> nn.Module:
    offset = 1 if (has_cls and kind != "cls") else 0
    if kind == "mean":
        return MeanPool(offset=offset)
    if kind == "cls":
        return ClsPool()
    if kind == "attentive":
        return AttentivePool(dim, offset=offset)
    raise ValueError(f"unknown pooling: {kind!r}")
