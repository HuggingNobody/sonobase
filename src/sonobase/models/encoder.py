"""Spectrogram Transformer encoder.

A ViT-style encoder over spectrogram patches with parameter-free 2D
sine-cosine positional embeddings, so it accepts spectrograms of varying time
length without re-initialising anything. ``forward`` returns a pooled clip-level
embedding; ``forward_features`` exposes the full token sequence for dense /
frame-level use.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from sonobase.config import ModelConfig
from sonobase.models.blocks import TransformerBlock
from sonobase.models.patch_embed import PatchEmbed
from sonobase.models.pooling import build_pool


def _sincos_1d(dim: int, positions: torch.Tensor) -> torch.Tensor:
    omega = torch.arange(dim // 2, dtype=torch.float32) / max(1, dim // 2)
    omega = 1.0 / (10000.0**omega)
    out = positions[:, None].float() * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def build_2d_sincos_pos_embed(dim: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """Row-major ``(grid_h * grid_w, dim)`` 2D sine-cosine positional embedding."""
    if dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4 for 2D sincos embeddings")
    gy, gx = torch.meshgrid(
        torch.arange(grid_h), torch.arange(grid_w), indexing="ij"
    )
    emb_h = _sincos_1d(dim // 2, gy.reshape(-1))
    emb_w = _sincos_1d(dim // 2, gx.reshape(-1))
    return torch.cat([emb_h, emb_w], dim=1)


class SpectrogramTransformer(nn.Module):
    def __init__(self, config: ModelConfig | None = None, **overrides: object) -> None:
        super().__init__()
        config = config or ModelConfig()
        if overrides:
            config = replace(config, **overrides)  # type: ignore[arg-type]
        self.config = config

        self.patch_embed = PatchEmbed(
            config.patch_freq, config.patch_time, config.in_chans, config.embed_dim
        )
        self.use_cls_token = config.use_cls_token
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList(
            TransformerBlock(config.embed_dim, config.num_heads, config.mlp_ratio, config.dropout)
            for _ in range(config.depth)
        )
        self.norm = nn.LayerNorm(config.embed_dim)
        self.pool = build_pool(config.pool, config.embed_dim, has_cls=self.use_cls_token)

    @property
    def embed_dim(self) -> int:
        return self.config.embed_dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens, (gh, gw) = self.patch_embed(x)
        pos = build_2d_sincos_pos_embed(self.config.embed_dim, gh, gw)
        tokens = tokens + pos.to(tokens.device, tokens.dtype).unsqueeze(0)
        if self.use_cls_token:
            cls = self.cls_token.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.forward_features(x))

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience alias for inference-time feature extraction."""
        self.eval()
        return self.forward(x)
