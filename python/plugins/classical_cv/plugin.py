"""The classical-CV plugin: CT findings that have no deep model behind them.

Three analyses, all rule-based, all on the CPU:

* ``nodule`` — the solid nodules of a CT,
* ``airway`` — the airway tree and the bronchiectasis criteria,
* ``embolism`` — the right-ventricular / left-ventricular ratio.

The analysis is selected with the ``analysis`` option (or the ``task``
option), so one plugin covers the three findings that had to be dropped
from the model registry when the VRAM budget turned out to be 12 GB.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from plugins.base import (
    InferenceInput,
    InferenceOutput,
    ModalityMetadata,
    ModalityPlugin,
    registry,
)
from plugins.classical_cv.rules import (
    analyse_airways,
    analyse_pulmonary_embolism,
    detect_nodules,
    lung_mask_from_hu,
)

logger = logging.getLogger(__name__)

#: The three analyses this plugin offers.
ANALYSES = ("nodule", "airway", "embolism")

DEFAULT_ANALYSIS = "nodule"


class ClassicalCVPlugin(ModalityPlugin):
    """Rule-based CT analysis — no weights, no GPU, no download."""

    #: There is no model file, so the plugin is cheap enough to load at boot.
    lazy = False

    def __init__(self, name: str = "classical_cv"):
        self.name = name
        self._loaded = False

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name=self.name,
            display_name="Classical CT Analysis",
            version="1",
            description=(
                "Rule-based CT analysis: pulmonary nodules (Fleischner size "
                "criteria), the airway tree (Pi10 and the bronchiectasis "
                "criteria) and the RV/LV ratio of a contrast CT. No deep "
                "model, no GPU — the measurements carry the evidence."
            ),
            input_types=["application/x-nifti", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=0,
            supported_devices=["cpu"],
            tags=["ct", "classical", "rules"],
        )

    def load_model(self, device: Any) -> None:
        # There is nothing to load: the analysis is a set of rules.
        self._loaded = True

    def unload_model(self) -> None:
        self._loaded = False

    # -- input ---------------------------------------------------------------

    def _load_volume(
        self, path: str, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """The HU values of a volume and its voxel spacing.

        A NIfTI file carries its voxel size in the header. A NumPy file
        does not: the measurements of this plugin are in millimetres
        (the diameter of a nodule, the length of an airway), so the
        caller has to state the voxel size - without it the numbers
        would be in the wrong unit.
        """
        suffix = Path(path).suffix.lower()
        if suffix == ".npy":
            volume = np.load(path)
            raw = (options or {}).get("voxel_size_mm") or (options or {}).get("spacing")
            if not raw:
                raise ValueError(
                    "a NumPy volume carries no voxel size, so the measurements "
                    "would be in the wrong unit: state the voxel size in "
                    "millimetres (voxel_size_mm), or use a NIfTI file, which "
                    "carries it in its header."
                )
            spacing = tuple(float(value) for value in raw)
            if len(spacing) != 3 or any(value <= 0 for value in spacing):
                raise ValueError(
                    "the voxel size must have three positive values (depth, height, width)"
                )
        elif suffix in (".nii", ".nii.gz"):
            import nibabel as nib

            image = nib.load(str(path))
            volume = np.asarray(image.dataobj, dtype=np.float32)
            # NIfTI stores (x, y, z); the rules work in (z, y, x).
            volume = np.transpose(volume, (2, 1, 0))
            zooms = image.header.get_zooms()
            spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
        elif suffix == ".dcm":
            import pydicom

            dataset = pydicom.dcmread(str(path))
            volume = np.asarray(dataset.pixel_array, dtype=np.float32)
            spacing = (1.0, 1.0, 1.0)
        else:
            raise ValueError(f"unsupported CT format: {suffix}")

        volume = np.asarray(volume, dtype=np.float32)
        if volume.ndim != 3:
            raise ValueError(f"expected a 3D volume, got shape {volume.shape}")
        return volume, spacing

    def preprocess(self, input_data: InferenceInput) -> Any:
        volume, spacing = self._load_volume(input_data.data_path, input_data.options)
        # The rules work on a lung mask; the CT quantitative model would
        # give a much better one, but a threshold is enough to look inside
        # and it keeps the plugin free of any dependency.
        lung = lung_mask_from_hu(volume)
        return {"volume": volume, "spacing": spacing, "lung": lung}

    # -- inference -----------------------------------------------------------

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        analysis = str(
            options.get("analysis") or options.get("task") or DEFAULT_ANALYSIS
        ).lower()
        if analysis not in ANALYSES:
            raise ValueError(
                f"unknown analysis {analysis!r}; use one of {', '.join(ANALYSES)}"
            )
        volume = preprocessed["volume"]
        spacing = preprocessed["spacing"]
        lung = preprocessed["lung"]

        if analysis == "nodule":
            result = detect_nodules(volume, spacing, lung)
        elif analysis == "airway":
            result = analyse_airways(volume, spacing, lung)
        else:
            result = analyse_pulmonary_embolism(volume, spacing)

        return {"analysis": analysis, "result": result}

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        analysis = raw_output["analysis"]
        result = raw_output["result"]
        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "analysis": analysis,
                **result,
                "clinical_note": (
                    "Rule-based measurement, not a learned prediction. Every "
                    "finding carries the number it was derived from, so it can "
                    "be checked against the images. A measurement is a "
                    "measurement — the radiologist still reads the scan."
                ),
            },
            metadata={"analysis": analysis, "engine": "classical_cv"},
        )


def register_classical_cv_plugin(name: str = "classical_cv") -> Optional[ClassicalCVPlugin]:
    """Register the classical CV plugin with the global registry."""
    plugin = ClassicalCVPlugin(name=name)
    registry.register(plugin)
    logger.info("registered plugin: %s", plugin.metadata.name)
    return plugin
