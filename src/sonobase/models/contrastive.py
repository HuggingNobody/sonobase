"""Contrastive audio pretraining (SimCLR-style NT-Xent).

Two augmented views of a clip are encoded and projected; the NT-Xent loss pulls
the two views of the same clip together and pushes apart every other clip in the
batch. The projection head is discarded after pretraining -- the encoder is the
reusable audio backbone.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sonobase.config import ModelConfig
from sonobase.models.encoder import SpectrogramTransformer


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """NT-Xent / InfoNCE loss (Torch counterpart of :func:`sonobase.losses.info_nce`)."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    batch = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.t()) / temperature
    eye = torch.eye(2 * batch, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    targets = torch.cat(
        [torch.arange(batch, device=z.device) + batch, torch.arange(batch, device=z.device)]
    )
    return F.cross_entropy(sim, targets)


class ProjectionHead(nn.Module):
    """2-layer MLP projection head with a batch-norm bottleneck."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContrastiveAudioModel(nn.Module):
    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        encoder: SpectrogramTransformer | None = None,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        config = config or ModelConfig()
        self.config = config
        self.temperature = temperature
        self.encoder = encoder or SpectrogramTransformer(config)
        self.projector = ProjectionHead(
            self.encoder.embed_dim, config.proj_hidden, config.proj_dim
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone embedding used for downstream tasks."""
        return self.encoder(x)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encode(x))

    def forward(self, view1: torch.Tensor, view2: torch.Tensor) -> dict[str, torch.Tensor]:
        z1 = self.project(view1)
        z2 = self.project(view2)
        loss = nt_xent(z1, z2, self.temperature)
        return {"loss": loss, "z1": z1, "z2": z2}
