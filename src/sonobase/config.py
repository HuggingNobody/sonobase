"""Configuration dataclasses for features, masking, models, and training.

These are plain dataclasses with light validation in ``__post_init__``. They
are deliberately framework-agnostic so the feature/masking pipeline can be used
without importing PyTorch.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any, TypeVar

from sonobase._typing import PathLike

_T = TypeVar("_T")


@dataclass
class FeatureConfig:
    """Parameters for log-mel spectrogram extraction.

    Defaults follow common practice for 16 kHz general-purpose audio SSL
    (``n_fft=400`` / ``hop=160`` gives 25 ms / 10 ms frames).
    """

    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 64
    f_min: float = 50.0
    f_max: float = 8000.0
    power: float = 2.0
    log_offset: float = 1e-6
    center: bool = True

    def __post_init__(self) -> None:
        if self.win_length > self.n_fft:
            raise ValueError("win_length must not exceed n_fft")
        if not 0.0 <= self.f_min < self.f_max:
            raise ValueError("require 0 <= f_min < f_max")
        if self.f_max > self.sample_rate / 2:
            raise ValueError("f_max must not exceed the Nyquist frequency")

    @property
    def n_freq(self) -> int:
        """Number of positive-frequency STFT bins."""
        return self.n_fft // 2 + 1


@dataclass
class MaskConfig:
    """Patch-masking parameters for masked spectrogram modelling."""

    strategy: str = "random"  # one of {"random", "block", "timefreq"}
    patch_freq: int = 16
    patch_time: int = 16
    mask_ratio: float = 0.6
    min_block: int = 3
    max_block: int = 6

    def __post_init__(self) -> None:
        if self.strategy not in {"random", "block", "timefreq"}:
            raise ValueError(f"unknown masking strategy: {self.strategy!r}")
        if not 0.0 <= self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie in [0, 1)")
        if self.min_block > self.max_block:
            raise ValueError("min_block must not exceed max_block")


@dataclass
class ModelConfig:
    """Backbone / self-supervised head hyper-parameters."""

    embed_dim: int = 192
    depth: int = 6
    num_heads: int = 3
    mlp_ratio: float = 4.0
    patch_freq: int = 16
    patch_time: int = 16
    in_chans: int = 1
    dropout: float = 0.0
    pool: str = "mean"  # one of {"mean", "cls", "attentive"}
    use_cls_token: bool = False
    decoder_dim: int = 128
    decoder_depth: int = 2
    decoder_heads: int = 4
    proj_dim: int = 128
    proj_hidden: int = 512

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.pool not in {"mean", "cls", "attentive"}:
            raise ValueError(f"unknown pooling: {self.pool!r}")
        if self.pool == "cls":
            self.use_cls_token = True


@dataclass
class TrainConfig:
    """Optimisation and logging schedule for the pretraining loops."""

    lr: float = 1.5e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 500
    max_steps: int = 10000
    batch_size: int = 64
    grad_clip: float = 1.0
    temperature: float = 0.2
    mask_ratio: float = 0.75
    seed: int = 42
    log_every: int = 50
    ckpt_every: int = 1000
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.warmup_steps > self.max_steps:
            raise ValueError("warmup_steps cannot exceed max_steps")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")


def _from_mapping(cls: type[_T], data: Mapping[str, Any]) -> _T:
    """Build a dataclass from a mapping, ignoring unknown keys.

    Tuples are reconstructed from JSON lists so that ``betas`` survives a
    round-trip through :func:`json.dumps`.
    """

    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            continue
        kwargs[key] = tuple(value) if isinstance(value, list) else value
    return cls(**kwargs)


@dataclass
class Config:
    """Top-level configuration bundling every sub-config.

    This is the object serialized to / from JSON and printed by ``sonobase
    info``.
    """

    feature: FeatureConfig = field(default_factory=FeatureConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": asdict(self.feature),
            "mask": asdict(self.mask),
            "model": asdict(self.model),
            "train": asdict(self.train),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        return cls(
            feature=_from_mapping(FeatureConfig, data.get("feature", {})),
            mask=_from_mapping(MaskConfig, data.get("mask", {})),
            model=_from_mapping(ModelConfig, data.get("model", {})),
            train=_from_mapping(TrainConfig, data.get("train", {})),
        )

    def save_json(self, path: PathLike) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    @classmethod
    def load_json(cls, path: PathLike) -> Config:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


__all__ = [
    "Config",
    "FeatureConfig",
    "MaskConfig",
    "ModelConfig",
    "TrainConfig",
]
