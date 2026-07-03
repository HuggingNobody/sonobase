import pytest

torch = pytest.importorskip("torch")

from sonobase.config import ModelConfig
from sonobase.models.contrastive import ContrastiveAudioModel, nt_xent


def _model():
    config = ModelConfig(embed_dim=64, depth=1, num_heads=4, proj_hidden=64, proj_dim=32)
    return ContrastiveAudioModel(config, temperature=0.2)


def test_contrastive_forward(spec_batch):
    model = _model()
    v1 = torch.from_numpy(spec_batch)
    v2 = torch.from_numpy(spec_batch) + 0.01 * torch.randn_like(v1)
    out = model(v1, v2)
    assert out["loss"].item() >= 0.0
    assert out["z1"].shape == (4, 32)


def test_encode_returns_backbone_embedding(spec_batch):
    model = _model()
    emb = model.encode(torch.from_numpy(spec_batch))
    assert emb.shape == (4, 64)


def test_nt_xent_aligned_lower_than_random():
    torch.manual_seed(0)
    z = torch.randn(8, 16)
    aligned = nt_xent(z, z.clone(), temperature=0.2)
    random = nt_xent(z, torch.randn(8, 16), temperature=0.2)
    assert aligned.item() < random.item()


def test_contrastive_gradients_flow(spec_batch):
    model = _model()
    v = torch.from_numpy(spec_batch)
    out = model(v, v + 0.01 * torch.randn_like(v))
    out["loss"].backward()
    assert any(p.grad is not None for p in model.parameters())
