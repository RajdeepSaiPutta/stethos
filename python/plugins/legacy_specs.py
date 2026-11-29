"""The constants of the five legacy models, without the torch runtime.

The five models that predate the in-house work - the breath classifier,
the chest X-ray classifier, the chest X-ray segmenter, the spirometry
transformer and the fusion head - are now served by ONNX Runtime. Their
architectures live in :mod:`plugins.legacy_models`, which imports torch;
the sidecar must not import it, so the constants they share live here,
in a module that only needs the standard library.

The constants are the contract between the exporter, the plugin and the
frontend: a class list that is reordered in one place and not in the
others would silently relabel every finding.
"""

from __future__ import annotations

__all__ = [
    "BREATH_CLASS_NAMES",
    "CHEXNET_PATHOLOGIES",
    "LUNG_CLASSES",
    "PFT_PARAMETERS",
    "OBSTRUCTION_PATTERNS",
    "RISK_LEVELS",
    "FUSION_MODALITY_DIMS",
]

#: The four classes of the breath-sound classifier.
BREATH_CLASS_NAMES = ["normal", "crackle", "wheeze", "both"]

#: The fourteen CheXNet-style pathology classes of the chest X-ray
#: classifier.
CHEXNET_PATHOLOGIES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

#: The segmentation classes of the chest X-ray segmenter.
LUNG_CLASSES = ["background", "left_lung", "right_lung", "heart", "trachea"]

#: The pulmonary function parameters, in the order the model expects them.
PFT_PARAMETERS = [
    "FVC",
    "FEV1",
    "FEV1_FVC",
    "FEF25_75",
    "PEF",
    "FIVC",
    "FIF50",
    "MVV",
    "TLC",
    "RV",
    "DLCO",
]

#: The four obstruction patterns the spirometry classifier distinguishes.
OBSTRUCTION_PATTERNS = ["Normal", "Obstructive", "Restrictive", "Mixed"]

#: The five risk levels of the fusion head.
RISK_LEVELS = ["Very Low", "Low", "Moderate", "High", "Very High"]

#: The feature width of every modality the fusion head accepts.
FUSION_MODALITY_DIMS = {
    "breath": 4,
    "cxr": 14,
    "spirometry": 11,
    "clinical": 20,
}
