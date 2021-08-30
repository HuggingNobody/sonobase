"""Neural backbones and self-supervised models.

Everything in this subpackage needs the optional ``torch`` extra. Importing
``sonobase.models`` itself is cheap and does **not** import PyTorch; the model
classes are only imported on first access.
"""

from __future__ import annotations

from sonobase.models._torch import require_torch, torch_available

__all__ = ["require_torch", "torch_available"]
