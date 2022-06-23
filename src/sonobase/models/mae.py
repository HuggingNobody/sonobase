"""Masked Spectrogram Autoencoder (MAE for audio).

The encoder sees only a random subset of patches; a lightweight decoder then
reconstructs the masked patches from the encoded visible tokens plus a shared
learnable mask token. Reconstruction is done in patch (pixel) space with an MSE
loss on the masked positions -- the audio analogue of He et al. (2022).
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from sonobase.config import ModelConfig
from sonobase.models.blocks import TransformerBlock
from sonobase.models.encoder import build_2d_sincos_pos_embed
from sonobase.models.patch_embed import PatchEmbed


class MaskedSpectrogramAutoencoder(nn.Module):
    def __init__(
        self,
        config: ModelConfig | None = None,
        mask_ratio: float = 0.75,
        **overrides: object,
    ) -> None:
        super().__init__()
        config = config or ModelConfig()
        if overrides:
            config = replace(config, **overrides)  # type: ignore[arg-type]
        self.config = config
        self.mask_ratio = mask_ratio
        self.patch_freq = config.patch_freq
        self.patch_time = config.patch_time
        self.patch_dim = config.in_chans * config.patch_freq * config.patch_time

        # --- encoder ---
        self.patch_embed = PatchEmbed(
            config.patch_freq, config.patch_time, config.in_chans, config.embed_dim
        )
        self.enc_blocks = nn.ModuleList(
            TransformerBlock(config.embed_dim, config.num_heads, config.mlp_ratio, config.dropout)
            for _ in range(config.depth)
        )
        self.enc_norm = nn.LayerNorm(config.embed_dim)

        # --- decoder ---
        self.decoder_embed = nn.Linear(config.embed_dim, config.decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.dec_blocks = nn.ModuleList(
            TransformerBlock(config.decoder_dim, config.decoder_heads, config.mlp_ratio)
            for _ in range(config.decoder_depth)
        )
        self.dec_norm = nn.LayerNorm(config.decoder_dim)
        self.decoder_pred = nn.Linear(config.decoder_dim, self.patch_dim)

    # ------------------------------------------------------------------ utils
    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """``(B, C, F, T) -> (B, N, C*pf*pt)`` in row-major patch order."""
        pf, pt = self.patch_freq, self.patch_time
        b, c, f, t = imgs.shape
        gh, gw = f // pf, t // pt
        x = imgs.reshape(b, c, gh, pf, gw, pt)
        x = torch.einsum("bchpwq->bhwcpq", x)
        return x.reshape(b, gh * gw, c * pf * pt)

    def random_masking(
        self, x: torch.Tensor, mask_ratio: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, d = x.shape
        len_keep = max(1, int(round(n * (1.0 - mask_ratio))))
        noise = torch.rand(b, n, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d))
        mask = torch.ones(b, n, device=x.device)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, 1, ids_restore)
        return x_masked, mask, ids_restore

    # -------------------------------------------------------------- forward
    def forward_encoder(
        self, imgs: torch.Tensor, mask_ratio: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
        tokens, grid = self.patch_embed(imgs)
        pos = build_2d_sincos_pos_embed(self.config.embed_dim, *grid)
        tokens = tokens + pos.to(tokens.device, tokens.dtype).unsqueeze(0)
        tokens, mask, ids_restore = self.random_masking(tokens, mask_ratio)
        for block in self.enc_blocks:
            tokens = block(tokens)
        return self.enc_norm(tokens), mask, ids_restore, grid

    def _restore_tokens(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """Re-insert learnable mask tokens and unshuffle back to patch order."""
        b, kept, d = x.shape
        n = ids_restore.shape[1]
        mask_tokens = self.mask_token.expand(b, n - kept, -1)
        x = torch.cat([x, mask_tokens], dim=1)
        return torch.gather(x, 1, ids_restore.unsqueeze(-1).expand(-1, -1, d))

    def forward_decoder(
        self, latent: torch.Tensor, ids_restore: torch.Tensor, grid: tuple[int, int]
    ) -> torch.Tensor:
        x = self.decoder_embed(latent)
        x = self._restore_tokens(x, ids_restore)
        pos = build_2d_sincos_pos_embed(self.config.decoder_dim, *grid)
        x = x + pos.to(x.device, x.dtype).unsqueeze(0)
        for block in self.dec_blocks:
            x = block(x)
        return self.decoder_pred(self.dec_norm(x))

    def forward_loss(
        self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        target = self.patchify(imgs)
        loss = ((pred - target) ** 2).mean(dim=-1)  # (B, N)
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)

    def forward(
        self, imgs: torch.Tensor, mask_ratio: float | None = None
    ) -> dict[str, torch.Tensor]:
        if imgs.dim() == 3:
            imgs = imgs.unsqueeze(1)
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, ids_restore, grid = self.forward_encoder(imgs, ratio)
        pred = self.forward_decoder(latent, ids_restore, grid)
        loss = self.forward_loss(imgs, pred, mask)
        return {"loss": loss, "pred": pred, "mask": mask}
