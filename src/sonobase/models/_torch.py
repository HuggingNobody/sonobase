"""Helpers for the optional PyTorch dependency.

The neural backbones live under ``sonobase.models`` and require PyTorch, which
is an *optional* extra. These helpers keep the error message friendly when it
is missing and let callers feature-detect it.
"""

from __future__ import annotations

import importlib.util
from types import ModuleType


def torch_available() -> bool:
    """Return ``True`` when PyTorch can be imported."""
    return importlib.util.find_spec("torch") is not None


def require_torch() -> ModuleType:
    """Import and return the ``torch`` module, or raise a helpful error."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - only hit without torch
        raise ImportError(
            "This feature requires PyTorch. Install it with "
            "`pip install 'sonobase[torch]'` (or `pip install torch`)."
        ) from exc
    return torch
