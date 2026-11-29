"""Classical computer vision for the CT findings that had no deep model."""

from plugins.classical_cv.plugin import (  # noqa: F401
    ANALYSES,
    ClassicalCVPlugin,
    register_classical_cv_plugin,
)
from plugins.classical_cv.rules import (  # noqa: F401
    analyse_airways,
    analyse_pulmonary_embolism,
    detect_nodules,
    lung_mask_from_hu,
)

__all__ = [
    "ANALYSES",
    "ClassicalCVPlugin",
    "register_classical_cv_plugin",
    "analyse_airways",
    "analyse_pulmonary_embolism",
    "detect_nodules",
    "lung_mask_from_hu",
]
