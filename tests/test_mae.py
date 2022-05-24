import pytest

torch = pytest.importorskip("torch")

from sonobase.config import ModelConfig
from sonobase.models import MaskedSpectrogramAutoencoder


def _mae(**extra):
    config = ModelConfig(
        embed_dim=64,
        depth=2,
        num_heads=4,
        decoder_dim=32,
        decoder_depth=1,
        decoder_heads=4,
    )
    return MaskedSpectrogramAutoencoder(config, **extra)


def test_mae_forward_outputs(spec_batch):
    model = _mae(mask_ratio=0.75)
    out = model(torch.from_numpy(spec_batch))
    assert set(out) == {"loss", "pred", "mask"}
    assert out["loss"].item() >= 0.0
    # pred is (B, N, patch_dim), N = 24 patches, patch_dim = 16*16
    assert out["pred"].shape == (4, 24, 256)


def test_mae_mask_fraction(spec_batch):
    model = _mae(mask_ratio=0.75)
    out = model(torch.from_numpy(spec_batch))
    masked_fraction = out["mask"].mean().item()
    assert masked_fraction == pytest.approx(0.75, abs=0.1)


def test_mae_gradients_flow(spec_batch):
    model = _mae()
    out = model(torch.from_numpy(spec_batch))
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_patchify_shape(spec_batch):
    model = _mae()
    patches = model.patchify(torch.from_numpy(spec_batch).unsqueeze(1))
    assert patches.shape == (4, 24, 256)


def test_mask_ratio_override(spec_batch):
    model = _mae(mask_ratio=0.5)
    out = model(torch.from_numpy(spec_batch), mask_ratio=0.9)
    assert out["mask"].mean().item() == pytest.approx(0.9, abs=0.1)
