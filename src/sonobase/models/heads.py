"""Downstream heads for evaluating a pretrained backbone."""

from __future__ import annotations

import contextlib

import torch
from torch import nn

from sonobase.models.encoder import SpectrogramTransformer


class LinearProbe(nn.Module):
    """Linear classifier on top of a (usually frozen) encoder.

    This is the standard SSL evaluation protocol: freeze the backbone, train a
    single linear layer on the pooled embeddings, and report accuracy on a
    sound-event / audio-tagging task.
    """

    def __init__(
        self,
        encoder: SpectrogramTransformer,
        num_classes: int,
        *,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad_(False)
        self.head = nn.Linear(encoder.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = torch.no_grad() if self.freeze_encoder else contextlib.nullcontext()
        with ctx:
            features = self.encoder(x)
        if self.freeze_encoder:
            features = features.detach()
        return self.head(features)
