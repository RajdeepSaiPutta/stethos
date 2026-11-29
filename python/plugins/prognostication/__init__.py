"""Survival prognostication for non-small-cell lung cancer.

The feature extraction is pure NumPy; the model architectures (the Cox
proportional hazards model and the DeepSurv network) need the torch
runtime, and the sidecar does not. The architectures are therefore
imported lazily, so that starting the sidecar does not pull ~1 GB of
PyTorch into the process.
"""

from __future__ import annotations

from typing import Any

from .features import (
    CLINICAL_FEATURE_NAMES,
    FEATURE_NAMES,
    RADIOMIC_FEATURE_NAMES,
    ClinicalRecord,
    CTVolume,
    extract_features,
    feature_vector,
    read_ct_zip,
    read_rtstruct_zip,
    rasterise_contours,
    segment_lung,
)

__all__ = [
    "FEATURE_NAMES",
    "CLINICAL_FEATURE_NAMES",
    "RADIOMIC_FEATURE_NAMES",
    "ClinicalRecord",
    "CTVolume",
    "extract_features",
    "feature_vector",
    "read_ct_zip",
    "read_rtstruct_zip",
    "rasterise_contours",
    "segment_lung",
    "DeepSurv",
    "CoxPH",
    "cox_partial_loss",
    "concordance_index",
]

_LAZY = ("DeepSurv", "CoxPH", "cox_partial_loss", "concordance_index")


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from plugins.prognostication import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
