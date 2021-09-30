"""sonobase: self-supervised audio representation learning toolkit.

The top-level namespace re-exports the dependency-light building blocks
(configuration + NumPy feature extraction). Neural backbones live under
``sonobase.models`` and require the optional ``torch`` extra.
"""

from sonobase.config import (
    Config,
    FeatureConfig,
    MaskConfig,
    ModelConfig,
    TrainConfig,
)
from sonobase.features import LogMelSpectrogram
from sonobase.version import __version__

__all__ = [
    "Config",
    "FeatureConfig",
    "LogMelSpectrogram",
    "MaskConfig",
    "ModelConfig",
    "TrainConfig",
    "__version__",
]
