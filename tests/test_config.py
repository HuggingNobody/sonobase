import pytest

from sonobase.config import (
    Config,
    FeatureConfig,
    MaskConfig,
    ModelConfig,
    TrainConfig,
)


def test_config_dict_round_trip():
    cfg = Config()
    restored = Config.from_dict(cfg.to_dict())
    assert restored.to_dict() == cfg.to_dict()
    # betas must survive as a tuple, not a list
    assert isinstance(restored.train.betas, tuple)
    assert restored.train.betas == cfg.train.betas


def test_config_json_round_trip(tmp_path):
    cfg = Config(model=ModelConfig(embed_dim=128, num_heads=4))
    path = tmp_path / "config.json"
    cfg.save_json(path)
    loaded = Config.load_json(path)
    assert loaded.model.embed_dim == 128


def test_from_dict_ignores_unknown_keys():
    cfg = Config.from_dict({"feature": {"n_mels": 40, "bogus": 123}})
    assert cfg.feature.n_mels == 40


def test_feature_config_validation():
    with pytest.raises(ValueError):
        FeatureConfig(f_min=100.0, f_max=50.0)
    with pytest.raises(ValueError):
        FeatureConfig(f_max=9000.0)  # above Nyquist for 16 kHz


def test_mask_config_validation():
    with pytest.raises(ValueError):
        MaskConfig(strategy="nope")
    with pytest.raises(ValueError):
        MaskConfig(mask_ratio=1.0)


def test_model_config_cls_sets_flag():
    cfg = ModelConfig(pool="cls")
    assert cfg.use_cls_token is True


def test_model_config_head_divisibility():
    with pytest.raises(ValueError):
        ModelConfig(embed_dim=100, num_heads=3)


def test_train_config_validation():
    with pytest.raises(ValueError):
        TrainConfig(warmup_steps=10, max_steps=5)
    with pytest.raises(ValueError):
        TrainConfig(temperature=0.0)
