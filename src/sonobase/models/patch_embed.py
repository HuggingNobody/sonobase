"""Spectrogram patch embedding.

Turns a ``(B, 1, F, T)`` log-mel spectrogram into a sequence of patch tokens via
a strided convolution -- the standard ViT "patchify" projection applied to the
time-frequency plane.
"""

from __future__ import annotations

import torch
from torch import nn


class PatchEmbed(nn.Module):
    def __init__(
        self,
        patch_freq: int = 16,
        patch_time: int = 16,
        in_chans: int = 1,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.patch_freq = patch_freq
        self.patch_time = patch_time
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=(patch_freq, patch_time),
            stride=(patch_freq, patch_time),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Return ``(tokens, grid)`` where tokens is ``(B, N, embed_dim)``.

        ``grid = (n_freq_patches, n_time_patches)`` and tokens are ordered
        row-major over that grid.
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[-2] % self.patch_freq or x.shape[-1] % self.patch_time:
            raise ValueError(
                f"spectrogram {tuple(x.shape[-2:])} not divisible by patch "
                f"({self.patch_freq}, {self.patch_time})"
            )
        x = self.proj(x)  # (B, D, Hf, Wt)
        grid = (x.shape[2], x.shape[3])
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x, grid
