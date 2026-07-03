import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sonobase.config import ModelConfig
from sonobase.models import (
    SpectrogramTransformer,
    available_models,
    build_model,
)


def _small(**extra):
    return ModelConfig(embed_dim=64, depth=2, num_heads=4, **extra)


def test_encoder_pooled_shape(spec_batch):
    model = SpectrogramTransformer(_small())
    out = model(torch.from_numpy(spec_batch))
    assert out.shape == (4, 64)


def test_encoder_handles_variable_time():
    model = SpectrogramTransformer(_small())
    a = model(torch.randn(2, 64, 96))
    b = model(torch.randn(2, 64, 160))
    assert a.shape == b.shape == (2, 64)


def test_forward_features_returns_tokens(spec_batch):
    model = SpectrogramTransformer(_small())
    tokens = model.forward_features(torch.from_numpy(spec_batch))
    # 64/16 * 96/16 = 4 * 6 = 24 patch tokens
    assert tokens.shape == (4, 24, 64)


def test_cls_pooling(spec_batch):
    model = SpectrogramTransformer(_small(pool="cls"))
    tokens = model.forward_features(torch.from_numpy(spec_batch))
    assert tokens.shape[1] == 24 + 1  # extra CLS token
    assert model(torch.from_numpy(spec_batch)).shape == (4, 64)


def test_attentive_pooling(spec_batch):
    model = SpectrogramTransformer(_small(pool="attentive"))
    assert model(torch.from_numpy(spec_batch)).shape == (4, 64)


def test_build_model_registry():
    assert set(available_models()) >= {"mae", "contrastive", "spectrogram_transformer"}
    model = build_model("spectrogram_transformer", _small())
    assert isinstance(model, SpectrogramTransformer)


def test_build_model_unknown():
    with pytest.raises(KeyError):
        build_model("does-not-exist")


def test_embed_is_deterministic_in_eval(spec_batch):
    model = SpectrogramTransformer(_small())
    x = torch.from_numpy(spec_batch)
    first = model.embed(x).numpy()
    second = model.embed(x).numpy()
    np.testing.assert_allclose(first, second, atol=1e-6)
