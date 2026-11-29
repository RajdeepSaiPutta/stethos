"""CT quantitative analysis - lung mask and parenchymal tissue classification.

The model architecture needs the torch runtime; the sidecar does not. The
architecture is therefore imported lazily, so that starting the sidecar
does not pull ~1 GB of PyTorch into the process.
"""

from __future__ import annotations

from typing import Any

__all__ = ["CTQuantModel", "NUM_TISSUE_CLASSES", "TISSUE_NAMES"]


def __getattr__(name: str) -> Any:
    if name in ("CTQuantModel", "NUM_TISSUE_CLASSES", "TISSUE_NAMES"):
        from plugins.ct_quant import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
