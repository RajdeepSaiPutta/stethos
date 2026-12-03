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
from typing import Any, Dict, List, Optional, Tuple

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
    read_rtstruct_file,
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

#: The reason the workstation gives when the model cannot answer.
NO_TUMOUR_REASON = (
    "the model needs the gross tumour volume, which comes from the "
    "radiotherapy structure set, and no structure set was attached: five of "
    "the seven features of the model are tumour features, and a tumour that "
    "was never measured is not a tumour of zero"
)
NO_GTV_REASON = (
    "the structure set carries no gross tumour volume (GTV), so there is no "
    "tumour to measure and the model cannot answer"
)
NO_REFERENCE_REASON = (
    "the model metadata carries no cohort statistics, so the patient's risk "
    "cannot be placed against the training cohort and no band can be given"
)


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
                "Places the patient in the training cohort from the planning "
                "CT, the radiotherapy gross tumour volume and the clinical "
                "table, and reports a research estimate of survival at one, "
                "two and five years from a Cox model. The estimate ranks "
                "patients only moderately well (cross-validated C-index "
                "0.61) and is not a validated prognostic model. Without the "
                "structure set the gross tumour volume was never measured, "
                "so the model refuses and reports no risk."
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
        #: An in-memory volume has no path, so the path must not be asked
        #: about the file system.
        source_is_directory = False

        if isinstance(source, np.ndarray):
            volume = self._volume_from_array(source, options)
        elif path.is_dir():
            source_is_directory = True
            volume = self._volume_from_directory(path, options)
        elif path.suffix.lower() == ".zip":
            volume = read_ct_zip(path)
        elif path.suffix.lower() in (".npy", ".npz"):
            volume = self._volume_from_array(np.load(path), options)
        elif path.suffix.lower() in (".nii", ".nii.gz"):
            volume = self._volume_from_nifti(path)
        else:
            raise ValueError(f"unsupported prognostication input: {path.name}")

        # The gross tumour volume comes from the structure set. The clinic
        # has it in one of two shapes: a file next to the CT series, or a
        # zip archive. Both are read; a directory that holds the structure
        # set is searched for it.
        tumour_mask = None
        rtstruct = options.get("rtstruct_path") or options.get("structure_set_path")
        structure_source = ""
        if rtstruct:
            contours = read_rtstruct_zip(rtstruct) or read_rtstruct_file(rtstruct)
            structure_source = str(rtstruct)
        elif source_is_directory:
            found = self._find_rtstruct(path)
            if found:
                contours = read_rtstruct_file(found)
                structure_source = str(found)
            else:
                contours = {}
        else:
            contours = {}

        if contours:
            tumour_mask = rasterise_contours(contours, volume)

        clinical = self._clinical_from_options(options)
        values = extract_features(
            volume,
            tumour_mask if tumour_mask is not None else np.zeros(volume.shape, dtype=bool),
            clinical,
        )
        # A clinical value the caller did not provide is imputed with the
        # median of the training cohort (the same rule the trainer used).
        values, imputed = self._impute(values, self._model_metadata())
        has_tumour = bool(tumour_mask is not None and tumour_mask.any())
        values["__has_tumour__"] = has_tumour
        return {
            # The log transform of the skewed features is applied here, so
            # the model sees exactly what it was trained on.
            "features": transform_features(feature_vector(values)),
            "values": values,
            # Which clinical values were **not** measured and stand in the
            # place of a cohort median.  The panel says so next to the
            # number: a stage of "3" that was never stated by anybody is
            # not the stage of the patient.
            "imputed_features": imputed,
            "clinical": clinical,
            "has_tumour": has_tumour,
            # Why the model cannot answer, when it cannot.
            "unavailable_reason": (
                ""
                if has_tumour
                else (NO_TUMOUR_REASON if not structure_source else NO_GTV_REASON)
            ),
            "structure_set": structure_source,
        }

    @staticmethod
    def _find_rtstruct(directory: Path) -> Optional[Path]:
        """The structure set of a patient directory, if it holds one."""
        for file in sorted(directory.glob("*")):
            if not file.is_file():
                continue
            if file.suffix.lower() not in (".dcm", ".dicom", ""):
                continue
            try:
                import pydicom

                dataset = pydicom.dcmread(str(file), force=True, stop_before_pixels=True)
            except Exception:
                continue
            if str(getattr(dataset, "Modality", "")).upper() == "RTSTRUCT":
                return file
        return None

    def _volume_from_array(self, array: np.ndarray, options: Dict[str, Any]) -> CTVolume:
        data = np.asarray(array, dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0] if data.shape[-1] == 1 else data[0]
        if data.ndim != 3:
            raise ValueError("the CT volume must be three dimensional")
        spacing = options.get("voxel_size_mm") or options.get("spacing")
        if not spacing:
            # A NumPy volume carries no voxel size, and the gross tumour
            # volume - five of the seven features of the model - is a
            # volume in millilitres.  Assuming a voxel size would move
            # the tumour volume (and with it the risk) by the factor
            # between the real voxel size and the assumed one.
            raise ValueError(
                "a NumPy volume carries no voxel size, so the size of the "
                "tumour cannot be measured: the millilitres would be a guess. "
                "Use a NIfTI file or a DICOM series, which carry the voxel "
                "size, or state it in millimetres (voxel_size_mm)."
            )
        spacing = [float(v) for v in spacing]
        if len(spacing) != 3:
            raise ValueError("the voxel size must have three values (depth, height, width)")
        if any(value <= 0 for value in spacing):
            raise ValueError("the voxel size must be positive")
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

    def _impute(
        self, values: Dict[str, float], metadata: Dict[str, Any]
    ) -> Tuple[Dict[str, float], List[str]]:
        """Fill the clinical values the caller did not provide.

        The medians come from the training cohort and travel in the model
        metadata, so a patient without an age is scored the same way the
        training data was imputed.

        A median that is **not** in the metadata is not replaced by a
        zero: an age of 0 is a real age, and the model would be scored on
        a patient who does not exist. The model metadata is broken in that
        case, and the workstation says so.

        The names of the values that were filled in travel with the
        answer: the panel has to say that the number in front of it is
        the median of the cohort and not a measurement of the patient.
        """
        medians = metadata.get("impute_medians", {}) or {}
        imputed: List[str] = []
        for name in IMPUTABLE_CLINICAL_FEATURES:
            value = values.get(name)
            if value is None or not np.isfinite(value):
                median = medians.get(name)
                if median is None or not np.isfinite(float(median)):
                    raise RuntimeError(
                        f"the model metadata carries no median for {name}, so the "
                        "missing value cannot be imputed honestly"
                    )
                values[name] = float(median)
                imputed.append(name)
        return values, imputed

    # -- inference ----------------------------------------------------------

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        metadata = self._model_metadata()
        values = preprocessed.get("values", {}) or {}

        # Five of the seven features of the model are tumour features. A
        # patient without a delineated tumour has no feature vector the
        # model was ever trained on, so the graph is **not** run: the
        # numbers it would produce would be the numbers of a model that
        # was fed a tumour of zero.
        if not preprocessed.get("has_tumour", False):
            return {
                "available": False,
                "reason": preprocessed.get("unavailable_reason") or NO_TUMOUR_REASON,
                "values": values,
                "imputed_features": list(preprocessed.get("imputed_features") or []),
                "metadata": metadata,
            }

        # The risk of a patient is a statement about a cohort: without the
        # cohort statistics the score cannot be placed and no band can be
        # given.
        reference = metadata.get("score_reference") or {}
        if not reference.get("ensemble_scores"):
            return {
                "available": False,
                "reason": NO_REFERENCE_REASON,
                "values": values,
                "imputed_features": list(preprocessed.get("imputed_features") or []),
                "metadata": metadata,
            }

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
            "available": True,
            "deep_risk": deep_risk,
            "cox_risk": cox_risk,
            "features": features,
            "values": values,
            "imputed_features": list(preprocessed.get("imputed_features") or []),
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
        metadata = raw_output.get("metadata", {}) or {}
        values = raw_output.get("values", {}) or {}

        # The model could not answer: the answer says why and carries no
        # number. A risk score that was computed from a tumour that was
        # never measured is not a finding.
        if not raw_output.get("available", True):
            results: Dict[str, Any] = {
                "available": False,
                "reason": raw_output.get("reason", ""),
                "has_tumour": bool(values.get("__has_tumour__", False)),
                "imputed_features": list(raw_output.get("imputed_features") or []),
                "clinical_note": (
                    "The survival model cannot answer for this input, so it "
                    "reports no risk. The reason is above; the individual "
                    "measurements of the study stand on their own."
                ),
            }
            return InferenceOutput(
                modality=self.metadata.name,
                success=True,
                results=results,
                metadata={"model": self.model_key},
            )

        deep_risk = raw_output["deep_risk"]
        cox_risk = raw_output["cox_risk"]
        reference = metadata.get("score_reference") or {}

        # The two risk scores live on different scales; standardise them
        # with the statistics of the cohort before mixing them. The weight
        # of the Cox model was chosen by the cross-validation on the TCIA
        # cohort (0.5 - the linear Cox model and the network carry about
        # the same signal there).
        weight = float(metadata.get("ensemble_cox_weight", 0.5))
        deep_z = (deep_risk - float(reference["deep_mean"])) / float(reference["deep_std"])
        cox_z = (cox_risk - float(reference["cox_mean"])) / float(reference["cox_std"])
        combined = float((1.0 - weight) * deep_z + weight * cox_z)

        # The percentile of the patient in the cohort: the share of the
        # cohort it ranks above. The cohort is the out-of-fold one, so the
        # comparison is with patients the model did not see.
        cohort = np.asarray(reference.get("ensemble_scores") or [], dtype=np.float64)
        if cohort.size:
            percentile = float((cohort < combined).mean())
        else:
            percentile = float("nan")
        band = _risk_band(percentile) if np.isfinite(percentile) else ""

        results = {
            "available": True,
            "risk_score": round(combined, 4),
            "risk_percentile": round(percentile, 4) if np.isfinite(percentile) else None,
            "risk_band": band,
            "risk_percentile_of": int(reference.get("n_patients", cohort.size)),
            "risk_reference": reference.get("source", ""),
            "deep_surv_log_risk": round(deep_risk, 4),
            "cox_ph_log_risk": round(cox_risk, 4),
            "ensemble_cox_weight": weight,
            "survival_probability": self._survival_probabilities(
                raw_output["features"], cox_risk, metadata
            ),
            # The clinical values the model actually used - a missing one is
            # shown as the median it was imputed with, and the names of
            # those travel along so the panel can say which is which.
            "age": round(float(values.get("age", 0.0)), 1),
            "stage_group": round(float(values.get("stage_group", 0.0)), 1),
            "gtv_volume_ml": round(float(values.get("gtv_volume_ml", 0.0)), 1),
            "has_tumour": bool(values.get("__has_tumour__", False)),
            "imputed_features": list(raw_output.get("imputed_features") or []),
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
    """The band of a percentile in the training cohort."""
    if not np.isfinite(percentile):
        return ""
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
