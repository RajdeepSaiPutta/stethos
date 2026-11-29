"""Sidecar inference plugin for the NSCLC survival model.

The plugin answers the question a pulmonologist asks at a follow-up visit:
*"how risky is this patient's tumour?"*

It takes

* the planning CT (a DICOM series, a zipped series or a NIfTI volume),
* optionally the radiotherapy structure set with the gross tumour volume,
* the clinical variables (age, sex, TNM stage),

and returns a risk score, a risk band and the estimated survival
probability at one, two and five years.

The imaging features are computed by the same code that built the training
corpus (``plugins.prognostication.features``), so the model sees exactly
what it was trained on.

Inference runs through ONNX Runtime (CUDA execution provider when
available, CPU otherwise); the model is loaded lazily by the shared
``ModelManager``.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from plugins.base import InferenceInput, InferenceOutput, ModalityMetadata, ModalityPlugin
from plugins.prognostication.features import (
    FEATURE_NAMES,
    IMPUTABLE_CLINICAL_FEATURES,
    ClinicalRecord,
    CTVolume,
    extract_features,
    feature_vector,
    read_ct_zip,
    read_rtstruct_zip,
    rasterise_contours,
    stage_ordinal,
    transform_features,
)

logger = logging.getLogger(__name__)

__all__ = ["PrognosticationPlugin", "register_prognostication_plugin"]

#: The risk bands, expressed as percentiles of the training cohort.
RISK_BANDS = [
    (0.80, "high"),
    (0.50, "intermediate"),
    (0.00, "low"),
]


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    spread = float(values.std())
    if spread < 1e-12:
        return np.zeros_like(values)
    return (values - float(values.mean())) / spread


class PrognosticationPlugin(ModalityPlugin):
    """Survival risk stratification of lung cancer patients."""

    lazy = True

    def __init__(self, model_key: str = "prognostication_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="prognostication",
            display_name="Survival Risk Stratification",
            version="1.0",
            description=(
                "Estimates the risk of death from the planning CT, the "
                "radiotherapy gross tumour volume and the clinical table, "
                "and reports the estimated survival probability at one, two "
                "and five years."
            ),
            input_types=["application/dicom", "application/zip", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=64,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["prognostication", "survival", "oncology", "ct"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is None:
            if self.model_manager is None:
                raise RuntimeError("no model manager configured for the prognostication plugin")
            self._session = self.model_manager.get(self.model_key)

    def unload_model(self) -> None:
        self._session = None

    # -- preprocessing ------------------------------------------------------

    def preprocess(self, input_data: InferenceInput) -> Any:
        options = input_data.options or {}
        source = input_data.data if input_data.data is not None else input_data.data_path
        path = Path(str(source))

        if isinstance(source, np.ndarray):
            volume = self._volume_from_array(source, options)
        elif path.is_dir():
            volume = self._volume_from_directory(path, options)
        elif path.suffix.lower() == ".zip":
            volume = read_ct_zip(path)
        elif path.suffix.lower() in (".npy", ".npz"):
            volume = self._volume_from_array(np.load(path), options)
        elif path.suffix.lower() in (".nii", ".nii.gz"):
            volume = self._volume_from_nifti(path)
        else:
            raise ValueError(f"unsupported prognostication input: {path.name}")

        # The gross tumour volume comes from the structure set.
        tumour_mask = None
        rtstruct = options.get("rtstruct_path") or options.get("structure_set_path")
        if rtstruct:
            contours = read_rtstruct_zip(rtstruct)
            tumour_mask = rasterise_contours(contours, volume)

        clinical = self._clinical_from_options(options)
        values = extract_features(
            volume,
            tumour_mask if tumour_mask is not None else np.zeros(volume.shape, dtype=bool),
            clinical,
        )
        # A clinical value the caller did not provide is imputed with the
        # median of the training cohort (the same rule the trainer used).
        values = self._impute(values, self._model_metadata())
        values["__has_tumour__"] = bool(tumour_mask is not None and tumour_mask.any())
        return {
            # The log transform of the skewed features is applied here, so
            # the model sees exactly what it was trained on.
            "features": transform_features(feature_vector(values)),
            "values": values,
            "clinical": clinical,
            "has_tumour": bool(tumour_mask is not None and tumour_mask.any()),
        }

    def _volume_from_array(self, array: np.ndarray, options: Dict[str, Any]) -> CTVolume:
        data = np.asarray(array, dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0] if data.shape[-1] == 1 else data[0]
        if data.ndim != 3:
            raise ValueError("the CT volume must be three dimensional")
        spacing = options.get("spacing") or [1.0, 1.0, 1.0]
        spacing = [float(v) for v in spacing]
        if len(spacing) != 3:
            raise ValueError("spacing must have three values (z, y, x)")
        return CTVolume(
            hu=data,
            spacing=(spacing[0], spacing[1], spacing[2]),
            origin=(0.0, 0.0, 0.0),
            patient_id=str(options.get("patient_id", "")),
            metadata={"orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]},
        )

    def _volume_from_directory(self, path: Path, options: Dict[str, Any]) -> CTVolume:
        """Read a DICOM series that sits in a directory."""
        import shutil
        import tempfile

        import pydicom

        datasets = []
        for file in sorted(path.glob("*")):
            if not file.is_file():
                continue
            try:
                datasets.append(pydicom.dcmread(str(file), force=True))
            except Exception:
                continue
        datasets = [d for d in datasets if getattr(d, "Modality", "") == "CT"]
        if not datasets:
            raise ValueError(f"no CT images in {path}")

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "series.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                for index, dataset in enumerate(datasets):
                    dataset.save_as(Path(tmp) / f"{index:05d}.dcm")
                    zf.write(Path(tmp) / f"{index:05d}.dcm", f"{index:05d}.dcm")
            return read_ct_zip(archive)

    def _volume_from_nifti(self, path: Path) -> CTVolume:
        import nibabel as nib

        image = nib.load(str(path))
        data = np.asarray(image.dataobj, dtype=np.float32)
        # NIfTI stores the data in (x, y, z); the plugin works in (z, y, x).
        data = np.transpose(data, (2, 1, 0))
        zooms = image.header.get_zooms()
        spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
        return CTVolume(
            hu=data,
            spacing=spacing,
            origin=(0.0, 0.0, 0.0),
            metadata={"orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]},
        )

    def _clinical_from_options(self, options: Dict[str, Any]) -> ClinicalRecord:
        def number(name: str) -> float:
            """A clinical number, or ``nan`` when the caller did not give it."""
            value = options.get(name)
            if value is None or (isinstance(value, str) and not value.strip()):
                return float("nan")
            try:
                return float(value)
            except (TypeError, ValueError):
                return float("nan")

        gender = str(options.get("gender", options.get("sex", ""))).strip().lower()
        stage = str(options.get("stage", options.get("overall_stage", ""))).strip()
        if not stage or stage.upper() == "NA":
            stage_group = float("nan")
        else:
            stage_group = stage_ordinal(stage)
        return ClinicalRecord(
            patient_id=str(options.get("patient_id", "")),
            age=number("age"),
            male=1.0 if gender.startswith("m") else 0.0,
            t_stage=number("t_stage"),
            n_stage=number("n_stage"),
            m_stage=number("m_stage"),
            stage_group=stage_group,
            survival_days=0.0,
            event=0,
            histology=str(options.get("histology", "")),
        )

    def _impute(self, values: Dict[str, float], metadata: Dict[str, Any]) -> Dict[str, float]:
        """Fill the clinical values the caller did not provide.

        The medians come from the training cohort and travel in the model
        metadata, so a patient without an age is scored the same way the
        training data was imputed.
        """
        medians = metadata.get("impute_medians", {}) or {}
        for name in IMPUTABLE_CLINICAL_FEATURES:
            value = values.get(name)
            if value is None or not np.isfinite(value):
                values[name] = float(medians.get(name, 0.0))
        return values

    # -- inference ----------------------------------------------------------

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        metadata = self._model_metadata()
        mean = np.asarray(metadata.get("feature_mean", []), dtype=np.float64)
        std = np.asarray(metadata.get("feature_std", []), dtype=np.float64)
        features = np.asarray(preprocessed["features"], dtype=np.float64)
        # The model only uses the selected features; the full table is
        # built first so the indices stay in one place.
        indices = [int(i) for i in (metadata.get("feature_indices") or [])]
        if indices:
            features = features[indices]
        if mean.size == features.size:
            std = np.where(std < 1e-8, 1.0, std)
            features = (features - mean) / std
        else:
            logger.warning("the model metadata has no feature standardisation")

        batch = features.astype(np.float32)[None, :]
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: batch})
        deep_risk = float(np.asarray(outputs[0]).reshape(-1)[0])
        cox_risk = float(np.asarray(outputs[1]).reshape(-1)[0]) if len(outputs) > 1 else 0.0
        return {
            "deep_risk": deep_risk,
            "cox_risk": cox_risk,
            "features": features,
            "values": preprocessed.get("values", {}),
            "metadata": metadata,
        }

    def _model_metadata(self) -> Dict[str, Any]:
        """The metadata sidecar of the model (the registry owns it)."""
        if self.model_manager is None:
            return {}
        info = self.model_manager.registry.get(self.model_key)
        if info is None:
            return {}
        return dict(info.metadata or {})

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        deep_risk = raw_output["deep_risk"]
        cox_risk = raw_output["cox_risk"]
        metadata = raw_output.get("metadata", {}) or {}

        # The two risk scores live on different scales; standardise them
        # before mixing them. The weight of the Cox model was chosen by the
        # cross-validation on the TCIA cohort (0.5 - the linear Cox model
        # and the network carry about the same signal there).
        weight = float(metadata.get("ensemble_cox_weight", 0.5))
        combined = float(
            (1.0 - weight) * _zscore(np.asarray([deep_risk]))[0]
            + weight * _zscore(np.asarray([cox_risk]))[0]
        )
        percentile = float(options.get("risk_percentile", 0.0))
        band = _risk_band(percentile)

        values = raw_output.get("values", {}) or {}
        results: Dict[str, Any] = {
            "risk_score": round(combined, 4),
            "risk_percentile": round(percentile, 4),
            "risk_band": band,
            "deep_surv_log_risk": round(deep_risk, 4),
            "cox_ph_log_risk": round(cox_risk, 4),
            "ensemble_cox_weight": weight,
            "survival_probability": self._survival_probabilities(
                raw_output["features"], cox_risk, metadata
            ),
            # The clinical values the model actually used - a missing one is
            # shown as the median it was imputed with.
            "age": round(float(values.get("age", 0.0)), 1),
            "stage_group": round(float(values.get("stage_group", 0.0)), 1),
            "gtv_volume_ml": round(float(values.get("gtv_volume_ml", 0.0)), 1),
            "has_tumour": bool(values.get("__has_tumour__", False)),
            "clinical_note": (
                "Risk estimate for a patient with non-small-cell lung cancer "
                "treated with radiotherapy. The concordance index of the "
                "model is reported in the model card; the absolute numbers "
                "are only valid for a population like the training cohort."
            ),
        }
        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results=results,
            metadata={"model": self.model_key},
        )

    def _survival_probabilities(
        self, features: np.ndarray, cox_risk: float, metadata: Dict[str, Any]
    ) -> Dict[str, float]:
        """The Breslow survival estimate at one, two and five years."""
        times = metadata.get("cox_baseline_times") or []
        hazard = metadata.get("cox_baseline_hazard") or []
        if not times or not hazard:
            return {}
        times_arr = np.asarray(times, dtype=np.float64)
        hazard_arr = np.asarray(hazard, dtype=np.float64)
        out: Dict[str, float] = {}
        for label, days in (("1_year", 365.0), ("2_year", 730.0), ("5_year", 1825.0)):
            mask = times_arr <= days
            cumulative = float(hazard_arr[mask].sum()) if mask.any() else 0.0
            out[label] = round(float(np.exp(-cumulative * np.exp(cox_risk))), 4)
        return out


def _risk_band(percentile: float) -> str:
    for threshold, name in RISK_BANDS:
        if percentile >= threshold:
            return name
    return "low"


def register_prognostication_plugin(
    model_key: str = "prognostication_v1",
    model_manager: Any = None,
) -> Optional[PrognosticationPlugin]:
    """Register the prognostication plugin with the global registry."""
    from plugins.base import registry

    plugin = PrognosticationPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
    logger.info("registered plugin: %s", plugin.metadata.name)
    return plugin
