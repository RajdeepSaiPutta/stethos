"""CT emphysema plugin (subtype classification + severity regression).

The model architecture needs the torch runtime; the sidecar does not. The
architecture is therefore imported lazily, so that starting the sidecar
does not pull ~1 GB of PyTorch into the process.
"""

from __future__ import annotations

from typing import Any

__all__ = ["EmphysemaModel", "PATTERN_NAMES", "SEVERITY_MAX"]


def __getattr__(name: str) -> Any:
    if name in ("EmphysemaModel", "PATTERN_NAMES", "SEVERITY_MAX"):
        from plugins.ct_emphysema import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
