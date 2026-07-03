import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sonobase.config import ModelConfig, TrainConfig
from sonobase.models import MaskedSpectrogramAutoencoder, SpectrogramTransformer
from sonobase.train import Trainer, build_optimizer, mae_loss
from sonobase.train.optim import param_groups


def _mae():
    config = ModelConfig(
        embed_dim=64, depth=1, num_heads=4, decoder_dim=32, decoder_depth=1, decoder_heads=4
    )
    return MaskedSpectrogramAutoencoder(config)


def test_param_groups_split():
    model = SpectrogramTransformer(ModelConfig(embed_dim=64, depth=1, num_heads=4))
    groups = param_groups(model, weight_decay=0.05)
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    assert groups[0]["params"] and groups[1]["params"]


def test_build_optimizer_is_adamw():
    model = _mae()
    opt = build_optimizer(model, TrainConfig())
    assert isinstance(opt, torch.optim.AdamW)


def test_trainer_runs_steps(spec_batch):
    model = _mae()
    trainer = Trainer(model, TrainConfig(max_steps=3, warmup_steps=1, log_every=0), mae_loss)
    batch = torch.from_numpy(spec_batch)
    history = trainer.fit(batch for _ in range(3))
    assert len(history) == 3
    assert all(np.isfinite(history))
    assert trainer.step == 3


def test_trainer_respects_max_steps(spec_batch):
    model = _mae()
    trainer = Trainer(model, TrainConfig(max_steps=2, warmup_steps=1, log_every=0), mae_loss)
    batch = torch.from_numpy(spec_batch)
    trainer.fit(batch for _ in range(10))
    assert trainer.step == 2


def test_checkpoint_round_trip(tmp_path, spec_batch):
    model = _mae()
    trainer = Trainer(model, TrainConfig(max_steps=1, warmup_steps=0, log_every=0), mae_loss)
    trainer.fit([torch.from_numpy(spec_batch)])
    path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(str(path))
    state = torch.load(path, map_location="cpu")
    assert state["step"] == 1
    assert "model" in state
