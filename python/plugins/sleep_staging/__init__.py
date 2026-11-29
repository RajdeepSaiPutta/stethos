"""Sleep staging plugin (package entry point).

The model architecture needs the torch runtime; the sidecar does not. The
architecture is therefore imported lazily, so that starting the sidecar
does not pull ~1 GB of PyTorch into the process.
"""

from __future__ import annotations

from typing import Any

__all__ = ["SleepStagingModel", "STAGE_NAMES", "STAGE_INDEX", "NUM_STAGES"]


def __getattr__(name: str) -> Any:
    if name in ("SleepStagingModel", "STAGE_NAMES", "STAGE_INDEX", "NUM_STAGES"):
        from plugins.sleep_staging import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
