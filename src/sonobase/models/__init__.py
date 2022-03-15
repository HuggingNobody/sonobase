"""Neural backbones and self-supervised models.

Everything here needs the optional ``torch`` extra. Importing
``sonobase.models`` stays cheap: the concrete classes are loaded lazily on first
attribute access (or via :func:`build_model`), so ``import sonobase`` never pulls
in PyTorch.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from sonobase.models._torch import require_torch, torch_available

_LAZY: dict[str, tuple[str, str]] = {
    "SpectrogramTransformer": ("sonobase.models.encoder", "SpectrogramTransformer"),
    "MaskedSpectrogramAutoencoder": ("sonobase.models.mae", "MaskedSpectrogramAutoencoder"),
    "ContrastiveAudioModel": ("sonobase.models.contrastive", "ContrastiveAudioModel"),
    "LinearProbe": ("sonobase.models.heads", "LinearProbe"),
}

# Short names usable from configs / the CLI.
_BACKBONES: dict[str, str] = {
    "spectrogram_transformer": "SpectrogramTransformer",
    "mae": "MaskedSpectrogramAutoencoder",
    "contrastive": "ContrastiveAudioModel",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def available_models() -> list[str]:
    """Return the model names accepted by :func:`build_model`."""
    return sorted(_BACKBONES)


def build_model(name: str, *args: Any, **kwargs: Any) -> Any:
    """Instantiate a backbone by its short name (e.g. ``"mae"``)."""
    if name not in _BACKBONES:
        raise KeyError(f"unknown model {name!r}; available: {available_models()}")
    require_torch()
    cls = __getattr__(_BACKBONES[name])
    return cls(*args, **kwargs)


if TYPE_CHECKING:
    from sonobase.models.contrastive import ContrastiveAudioModel
    from sonobase.models.encoder import SpectrogramTransformer
    from sonobase.models.heads import LinearProbe
    from sonobase.models.mae import MaskedSpectrogramAutoencoder

__all__ = [
    "ContrastiveAudioModel",
    "LinearProbe",
    "MaskedSpectrogramAutoencoder",
    "SpectrogramTransformer",
    "available_models",
    "build_model",
    "require_torch",
    "torch_available",
]
