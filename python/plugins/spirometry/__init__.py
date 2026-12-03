"""Spirometry / pulmonary function test interpretation.

A transformer reads the sequence of pulmonary function parameters and
predicts the values of the most recent visit together with an
obstruction pattern. It is served as an ONNX graph through ONNX
Runtime; the standardisation of the inputs travels in the metadata
sidecar, so the plugin and the model always agree on it.

**The model was trained on synthetic PFT traces.** It is shipped so that
the workstation can be exercised end to end; its findings are not
clinical. See ``MODEL_CARDS.md``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from plugins.base import (
    InferenceInput,
    InferenceOutput,
    ModalityMetadata,
    ModalityPlugin,
    registry,
)
from plugins.legacy_specs import OBSTRUCTION_PATTERNS, PFT_PARAMETERS

logger = logging.getLogger(__name__)

__all__ = [
    "SpirometryPlugin",
    "register_spirometry_plugin",
    "extract_parameters",
    "PARAMETER_ALIASES",
]


#: The names a pulmonary function parameter can have in a file, with the
#: factor that brings the value into the unit the model expects (litre,
#: litre per second, ratio).  The workstation, the batch runner and the
#: exported files do not all spell a parameter the same way, and a
#: parameter that is not found is fed to the model as a zero - which the
#: model happily turns into a confident pattern.
PARAMETER_ALIASES: Dict[str, List[Tuple[str, float]]] = {
    "FVC": [("FVC", 1.0), ("fvc_l", 1.0), ("fvc", 1.0)],
    "FEV1": [("FEV1", 1.0), ("fev1_l", 1.0), ("fev1", 1.0)],
    "FEV1_FVC": [
        ("FEV1_FVC", 1.0),
        ("fev1_fvc", 1.0),
        ("FEV1/FVC", 1.0),
        ("ratio", 1.0),
    ],
    "FEF25_75": [
        ("FEF25_75", 1.0),
        ("fef25_75", 1.0),
        ("FEF25-75", 1.0),
        ("FEF2575", 1.0),
        ("fef25_75_lmin", 1.0 / 60.0),
    ],
    "PEF": [
        ("PEF", 1.0),
        ("pef", 1.0),
        ("pef_l_s", 1.0),
        ("pef_lmin", 1.0 / 60.0),
    ],
    "FIVC": [("FIVC", 1.0), ("fivc_l", 1.0), ("fivc", 1.0)],
    "FIF50": [("FIF50", 1.0), ("fif50", 1.0)],
    "MVV": [("MVV", 1.0), ("mvv_lmin", 1.0 / 60.0), ("mvv", 1.0)],
    "TLC": [("TLC", 1.0), ("tlc_l", 1.0), ("tlc", 1.0)],
    "RV": [("RV", 1.0), ("rv_l", 1.0), ("rv", 1.0)],
    "DLCO": [("DLCO", 1.0), ("dlco", 1.0)],
}


def _number(value: Any) -> Optional[float]:
    """A finite float, or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _from_curve(record: Dict[str, Any]) -> Dict[str, float]:
    """FVC and PEF read off a flow-volume loop, when the file has one.

    Two shapes are understood: a list of ``[volume, flow]`` pairs, and
    the parallel ``volume_exp`` / ``flow_exp`` arrays the workstation
    writes.
    """
    values: Dict[str, float] = {}

    curve = record.get("flow_volume_curve")
    points: List[Tuple[float, float]] = []
    if isinstance(curve, list) and curve:
        for point in curve:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                volume = _number(point[0])
                flow = _number(point[1])
                if volume is not None and flow is not None:
                    points.append((volume, flow))
    else:
        loop = record.get("flow_volume")
        if isinstance(loop, dict):
            volumes = loop.get("volume_exp") or []
            flows = loop.get("flow_exp") or []
            if isinstance(volumes, list) and isinstance(flows, list):
                for volume, flow in zip(volumes, flows):
                    volume_value = _number(volume)
                    flow_value = _number(flow)
                    if volume_value is not None and flow_value is not None:
                        points.append((volume_value, flow_value))

    if points:
        fvc = max(volume for volume, _ in points)
        peak = max(flow for _, flow in points)
        if fvc > 0:
            values["FVC"] = fvc
        if peak > 0:
            values["PEF"] = peak
    return values


def extract_parameters(record: Dict[str, Any]) -> Dict[str, float]:
    """Pull the pulmonary function parameters out of one record.

    The parameters are looked for in the nested ``parameters`` object the
    workstation writes and then in the record itself, under every name
    that is in common use.  A flow-volume loop fills in what is still
    missing.
    """
    if not isinstance(record, dict):
        return {}

    sources: List[Dict[str, Any]] = []
    nested = record.get("parameters")
    if isinstance(nested, dict):
        sources.append(nested)
    sources.append(record)

    values: Dict[str, float] = {}
    for name, aliases in PARAMETER_ALIASES.items():
        for source in sources:
            for key, factor in aliases:
                if key not in source:
                    continue
                number = _number(source[key])
                if number is None:
                    continue
                values[name] = number * factor
                break
            if name in values:
                break

    for name, number in _from_curve(record).items():
        values.setdefault(name, number)

    # The ratio is a measurement of its own, but when only the two
    # volumes are present it is exactly their quotient.
    if "FEV1_FVC" not in values and values.get("FEV1") and values.get("FVC"):
        values["FEV1_FVC"] = values["FEV1"] / values["FVC"]
    return values


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def _patients_in(data: Dict[str, Any]) -> int:
    """How many patients does this mapping hold?

    The shape of the training corpus is a mapping of a patient id to a
    record with a ``visits`` list. A file of one patient is a mapping of
    the fields of one visit.
    """
    if not data:
        return 0
    values = list(data.values())
    if all(
        isinstance(value, dict) and isinstance(value.get("visits"), list)
        for value in values
    ):
        return len(values)
    return 0


class SpirometryPlugin(ModalityPlugin):
    """Spirometry analysis: pattern classification, GOLD staging."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "spirometry_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_std: Optional[np.ndarray] = None
        # The measured FEV1 of the last visit of every patient the
        # workstation has seen, so that a second visit can be compared
        # with the first one.  The key is the patient: a change is a
        # comparison of two visits of the **same** person, and the
        # sidecar serves one machine with many patients.
        self._last_fev1: Dict[str, float] = {}

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="spirometry",
            display_name="Spirometry Analysis",
            version="1.0.0",
            description=(
                "Pulmonary function test interpretation: the measured values "
                "of the spirometer, the obstructive/restrictive pattern and "
                "the GOLD stage. The pattern comes from a model trained on "
                "synthetic traces and is not clinically validated. The GOLD "
                "stage is the measured FEV1 against the reference value of "
                "the GLI-2012 equations, so it needs the age, the sex and "
                "the height of the patient; without them there is no stage. "
                "The change since the last measured visit is reported with "
                "the FEV1Q index of the ERS/ATS standard of 2022."
            ),
            input_types=["application/json", "text/csv"],
            output_types=["application/json"],
            gpu_memory_mb=64,
            supported_devices=["cuda", "rocm", "cpu"],
            # No "gli": the plugin stages with the GOLD rule (the measured
            # FEV1 against the predicted one), not with the GLI z-scores.
            tags=["pulmonology", "spirometry", "pft", "gold"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is None:
            if self.model_manager is None:
                raise RuntimeError(
                    "no model manager configured for the spirometry plugin"
                )
            self._session = self.model_manager.get(self.model_key)
            self._load_scaler()

    def _load_scaler(self) -> None:
        """The standardisation of the inputs travels with the model."""
        scaler = {}
        try:
            info = self.model_manager.registry.get(self.model_key)
            if info is not None:
                scaler = info.metadata.get("scaler", {}) or {}
        except Exception:  # pragma: no cover - defensive
            scaler = {}
        mean = scaler.get("mean") or []
        std = scaler.get("std") or []
        if len(mean) == len(PFT_PARAMETERS) and len(std) == len(PFT_PARAMETERS):
            self._scaler_mean = np.asarray(mean, dtype=np.float32)
            self._scaler_std = np.asarray(std, dtype=np.float32)

    def unload_model(self) -> None:
        self._session = None
        self._scaler_mean = None
        self._scaler_std = None

    def _parse_input(self, path: str) -> List[Dict[str, float]]:
        """Parse JSON or CSV spirometry data.

        A file holds the visits of **one** patient. A file that holds
        several patients - the shape the training corpus has, and the
        shape of the ``spirometry-high-risk.json`` of the test data - is
        refused with a message that says what it found: the workstation
        answers about one patient, and a finding about "somebody in this
        file" would be a finding about nobody.
        """
        path = Path(path)
        if path.suffix.lower() == ".json":
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                patients = _patients_in(data)
                if patients:
                    raise ValueError(
                        f"this file holds {patients} patient"
                        f"{'s' if patients != 1 else ''}, not one - the "
                        "workstation analyses the visits of one patient at a "
                        "time. Open the file of a single patient."
                    )
                data = [data]
            return data
        elif path.suffix.lower() == ".csv":
            import pandas as pd

            df = pd.read_csv(path)
            return df.to_dict("records")
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")

    def _normalize(self, data: np.ndarray) -> np.ndarray:
        if self._scaler_mean is not None and self._scaler_std is not None:
            return (data - self._scaler_mean) / (self._scaler_std + 1e-8)
        return data

    def preprocess(self, input_data: InferenceInput) -> Any:
        if input_data.data is not None:
            records = input_data.data
            if isinstance(records, dict):
                records = [records]
        else:
            records = self._parse_input(input_data.data_path)
        # Extract parameters in order
        sequences = []
        usable = 0
        present: List[str] = []
        # The demographics of the patient.
        #
        # A record of a spirometry test holds the age, the sex and the
        # height of the person the test was made in, and they are the
        # ones of **this** test.  The reference equations and the FEV1Q
        # index need them, and the workstation used to look at the
        # options only - so a test that was entered with the age and
        # the height of the patient in it still got "no reference
        # values".  The last visit that holds them wins: it is the most
        # recent one.
        demographics: Dict[str, Any] = {}
        for r in records:
            if isinstance(r, dict):
                for key in ("age", "sex", "height_cm", "weight_kg", "ethnicity"):
                    value = r.get(key)
                    if value not in (None, ""):
                        demographics[key] = value
        for r in records:
            values = extract_parameters(r)
            if len(values) >= 2:
                usable += 1
            seq = [values.get(p, 0.0) for p in PFT_PARAMETERS]
            sequences.append(seq)
            # The names of the parameters that are actually in this
            # record.  A parameter that was not measured must not be
            # reported as a zero: "DLCO 0" is a different statement from
            # "DLCO not measured".
            present = [p for p in PFT_PARAMETERS if p in values]
        if usable == 0:
            # A model that is fed eleven zeros still returns a confident
            # pattern - it did exactly that in the workstation until this
            # check was added.  Better no finding than a made-up one.
            raise ValueError(
                "no pulmonary function parameters found in this file - "
                "the model needs at least FVC and FEV1"
            )
        measured = np.array(sequences, dtype=np.float32)
        normalized = self._normalize(measured)
        # The measured values travel with the raw output: the staging of
        # the obstruction compares the measured FEV1 with the predicted
        # one, and the prediction is in the standardised space.
        return {
            "normalized": normalized[np.newaxis, ...],
            "measured": measured,
            "present": present,
            "demographics": demographics,
        }

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        normalized = (
            preprocessed["normalized"] if isinstance(preprocessed, dict) else preprocessed
        )
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(
            None, {input_name: np.asarray(normalized, dtype=np.float32)}
        )
        return {
            "predicted": np.asarray(outputs[0])[0],
            "pattern_logits": np.asarray(outputs[1])[0],
            "measured": (
                preprocessed.get("measured") if isinstance(preprocessed, dict) else None
            ),
            "present": (
                preprocessed.get("present") if isinstance(preprocessed, dict) else None
            ),
            "demographics": (
                preprocessed.get("demographics") if isinstance(preprocessed, dict) else None
            ),
        }

    def _reference(
        self, demographics: Dict[str, Any], measured: Dict[str, float]
    ) -> Dict[str, Any]:
        """The reference values of the measurements, from the GLI-2012.

        The reference equations need the age, the sex and the height of
        the patient. When the record does not hold them, there is no
        reference value - and a missing reference value is **absent**,
        not zero.
        """
        from clinical.pft_reference import reference_values

        demographics = demographics or {}
        ethnicity = demographics.get("ethnicity") or "caucasian"
        return reference_values(
            age_years=demographics.get("age"),
            sex=demographics.get("sex"),
            height_cm=demographics.get("height_cm"),
            measured=measured,
            ethnicity=ethnicity,
        )

    def _previous_fev1(
        self, measured: Any, options: Dict[str, Any]
    ) -> Optional[float]:
        """The measured FEV1 of the visit before this one.

        Two sources, in this order:

        * the visits of the **same request** - a file of a patient with
          several visits holds all of them, and the last two are the
          ones to compare;
        * the value remembered from an earlier request, but only for
          the **same patient**: the sidecar serves one machine with
          many patients, and a change that compares two patients is not
          a change at all.

        Without a patient the workstation has no way of telling whether
        the last visit it saw was the same person, so it says nothing.
        """
        if measured is not None:
            rows = np.asarray(measured)
            index = PFT_PARAMETERS.index("FEV1")
            if rows.ndim == 2 and rows.shape[0] >= 2 and index < rows.shape[1]:
                candidate = float(rows[-2][index])
                # A measured FEV1 of zero litres is not a measurement:
                # nobody exhales nothing.  The array holds a zero for a
                # parameter that was not measured.
                if candidate > 0:
                    return candidate

        patient = (options or {}).get("patient_id")
        if not patient:
            return None
        return self._last_fev1.get(str(patient))

    def _remember_fev1(self, fev1: Optional[float], options: Dict[str, Any]) -> None:
        """Keep the measured FEV1 of this visit for the next one."""
        patient = (options or {}).get("patient_id")
        if not patient:
            return
        key = str(patient)
        if fev1 is None:
            self._last_fev1.pop(key, None)
        else:
            self._last_fev1[key] = float(fev1)

    def postprocess(self, raw_output: Dict[str, Any], options: Dict[str, Any]) -> InferenceOutput:
        predicted = np.asarray(raw_output["predicted"], dtype=np.float64)
        pattern_logits = raw_output["pattern_logits"]
        pattern_probs = _softmax(np.asarray(pattern_logits, dtype=np.float64))
        measured = raw_output.get("measured")

        # The regression head was trained on the **standardised** values,
        # so its output has to be brought back to litres and litres per
        # second before it is shown to anybody.
        predicted_values: List[float] = []
        for index, _ in enumerate(PFT_PARAMETERS):
            value = float(predicted[index]) if index < predicted.size else 0.0
            if (
                self._scaler_mean is not None
                and self._scaler_std is not None
                and index < len(self._scaler_mean)
            ):
                value = (
                    value * float(self._scaler_std[index])
                    + float(self._scaler_mean[index])
                )
            predicted_values.append(value)
        predicted_dict = {
            p: float(v) for p, v in zip(PFT_PARAMETERS, predicted_values)
        }

        patterns = list(OBSTRUCTION_PATTERNS)
        pattern = patterns[int(np.argmax(pattern_probs))]

        # The measured values of the most recent visit, in their own units.
        # Only the parameters that are actually in the record are reported:
        # a parameter that was not measured is missing, not zero.
        measured_dict: Dict[str, float] = {}
        if measured is not None:
            latest = np.asarray(measured)[-1]
            present = raw_output.get("present")
            names = list(present) if present else list(PFT_PARAMETERS)
            measured_dict = {
                p: float(latest[index])
                for index, p in enumerate(PFT_PARAMETERS)
                if index < latest.size and p in names
            }

        # The ratio is derived from the measured FEV1 and FVC when the
        # record does not spell it out: FEV₁/FVC = FEV₁ ÷ FVC, which is
        # the definition of the ratio and not a finding.  The reference
        # equations of the GLI-2012 need it as well.
        if "FEV1_FVC" not in measured_dict:
            fev1 = measured_dict.get("FEV1")
            fvc = measured_dict.get("FVC")
            if fev1 and fvc:
                measured_dict["FEV1_FVC"] = fev1 / fvc

        # GOLD staging. The grade is the measured FEV1 as a fraction of
        # the predicted one - the rule the guidelines use - and not the
        # measured FEV1 against a fixed litre threshold.
        #
        # The predicted one is the value of the **reference equations**
        # when the record holds the age, the sex and the height of the
        # patient. The model also predicts a value, but that one comes
        # from a model trained on synthetic traces: it is the model's
        # opinion about the patient, not what the published equations
        # say about a person of that age, sex and height. The two are
        # kept apart, and the reference value is the one that stages.
        #
        # The demographics come from the patient record when the request
        # carries them, and from the record of the test otherwise - a
        # test that was entered with the age and the height of the
        # patient in it has them.
        #
        # Only the fields that **are** there are taken: the patient
        # record of a patient without an age holds `age: None`, and
        # that must not erase the age of the test.
        demographics = dict(raw_output.get("demographics") or {})
        for key, value in ((options or {}).get("patient_demographics") or {}).items():
            if value not in (None, ""):
                demographics[key] = value
        if not demographics.get("ethnicity"):
            ethnicity = (options or {}).get("ethnicity")
            if ethnicity:
                demographics["ethnicity"] = ethnicity

        reference = self._reference(demographics, measured_dict)
        gold_stage = None
        fev1_measured = measured_dict.get("FEV1")
        # The GOLD stage is the measured FEV1 as a fraction of the
        # **reference** value of the GLI-2012 equations - the rule the
        # guidelines use.
        #
        # Without the reference values there is **no stage**.  The model
        # predicts a value as well, but that one comes from a model
        # trained on synthetic traces: it is the model's opinion about
        # the patient, not what the published equations say about a
        # person of that age, sex and height.  A clinical grade may not
        # be built on it, and the code said so in its own comment while
        # doing exactly that.
        fev1_reference = (
            (reference.get("values", {}).get("FEV1", {}) or {}).get("predicted")
        )
        if pattern in ("Obstructive", "Mixed"):
            if fev1_measured and fev1_reference and fev1_reference > 0:
                ratio = fev1_measured / fev1_reference
                if ratio >= 0.8:
                    gold_stage = "GOLD 1 (Mild)"
                elif ratio >= 0.5:
                    gold_stage = "GOLD 2 (Moderate)"
                elif ratio >= 0.3:
                    gold_stage = "GOLD 3 (Severe)"
                else:
                    gold_stage = "GOLD 4 (Very Severe)"

        # The change since the last measured visit.
        #
        # A change over time is a comparison of **two measured** values.
        # With no previous visit there is nothing to compare with, and
        # the answer is **absent** - the first visit of a patient is not
        # a "stable" patient, it is a patient with no history yet.  The
        # estimate of the model may not stand in for a measurement
        # either: it used to, and a missing FEV1 left a zero behind,
        # which made every next visit look like an improvement.
        #
        # The rule is the one of the ERS/ATS technical standard of 2022:
        # the FEV1Q index, the measured FEV1 divided by the first
        # percentile of the FEV1 of adults with lung disease.  The
        # standard has **no** number below which a change is
        # significant, so the workstation reports the change and its
        # direction and leaves the interpretation to the clinician.
        from clinical import pft_change

        fev1_current = measured_dict.get("FEV1")
        previous_fev1 = self._previous_fev1(measured, options)
        change_info = pft_change.change(
            fev1_current, previous_fev1, demographics.get("sex")
        )
        trend = change_info["direction"]
        self._remember_fev1(fev1_current, options)

        if reference.get("available"):
            clinical_note = (
                "The reference values are the ones of the GLI-2012 "
                "equations, for the age, the sex and the height of the "
                "patient. The pattern and the predicted values of the "
                "model come from a model that was trained on synthetic "
                "pulmonary function traces: it is not clinically "
                "validated, and it is not what stages the obstruction. "
                "Use the measured values and the reference ranges, and "
                "interpret them yourself."
            )
        else:
            clinical_note = (
                "The pattern and the predicted values come from a model "
                "that was trained on synthetic pulmonary function traces. "
                "It is not clinically validated: use the measured values "
                "and the flow-volume loop, and interpret them yourself. "
                "There are no reference values because "
                f"{reference.get('reason', 'the demographics of the patient are not in the record')}"
                ", and without them there is no GOLD stage either: the "
                "stage is the measured FEV1 against the predicted value "
                "of the GLI-2012 equations, and the prediction of the "
                "model is not that value."
            )

        # The note carries the change when there is one, so that the
        # numbers and the rule travel together.
        if change_info["direction"] is not None:
            change_l = change_info["change_l"]
            change_percent = change_info["change_percent"]
            change_text = (
                f" Since the last measured visit the FEV1 "
                f"{'fell' if change_l < 0 else 'rose'} by "
                f"{abs(change_l):.2f} L"
                + (f" ({change_percent:+.1f} %)." if change_percent is not None else ".")
            )
            if change_info["fev1q_current"] is not None:
                change_text += (
                    f" The FEV1Q is {change_info['fev1q_current']:.2f}"
                    f" (it was {change_info['fev1q_previous']:.2f}); the "
                    "ERS/ATS standard of 2022 has no number below which a "
                    "change is significant, so the interpretation is yours."
                )
            clinical_note += change_text

        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "pattern": pattern,
                "pattern_probabilities": {
                    p: float(v) for p, v in zip(patterns, pattern_probs)
                },
                "gold_stage": gold_stage,
                "predicted_values": predicted_dict,
                "measured_values": measured_dict,
                "reference_values": reference,
                # The direction of the change since the last measured
                # visit: "fell", "rose" or "unchanged".  It is absent
                # when there is no previous visit to compare with.
                "trend": trend,
                # The change itself: the two FEV1Q values, the change in
                # litre and in per cent, and the reference of the rule.
                "change": change_info,
                # The ratio is the **measured** one, or nothing at all.
                #
                # The regression head also predicts a ratio, but that one
                # comes from a model trained on synthetic traces. The
                # exports call this number "the measured FEV1/FVC", so
                # filling it with the estimate of the model would put an
                # estimate under the name of a measurement. The estimate
                # stays in ``predicted_values``, where it is labelled as
                # one.
                "fev1_fvc_ratio": measured_dict.get("FEV1_FVC"),
                "clinical_note": clinical_note,
            },
            metadata={
                "model": self.model_key,
                "parameters": PFT_PARAMETERS,
                "clinical_validation": "none - synthetic training data",
            },
        )


def register_spirometry_plugin(
    model_key: str = "spirometry_v1", model_manager: Any = None
) -> None:
    plugin = SpirometryPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
