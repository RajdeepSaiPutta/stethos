"""
FHIR R4 + CDS Hooks Export for Stethos.
Maps inference results to FHIR DiagnosticReport, ServiceRequest, and CDS Hooks cards.
"""
import json
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def _fhir_instant(value: datetime) -> str:
    """Format a datetime as a FHIR instant.

    FHIR wants UTC written with a ``Z`` suffix. ``isoformat`` on an
    aware UTC datetime already ends in ``+00:00``, so appending ``Z``
    produced ``...+00:00Z``, which the official validator rejects. A
    naive value is taken as UTC, because every caller here means UTC.
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return (
        value.astimezone(timezone.utc)
        .replace(tzinfo=None)
        .isoformat(timespec="seconds")
        + "Z"
    )


class FHIRResourceType(Enum):
    DIAGNOSTIC_REPORT = "DiagnosticReport"
    SERVICE_REQUEST = "ServiceRequest"
    OBSERVATION = "Observation"
    PATIENT = "Patient"
    ENCOUNTER = "Encounter"
    DOCUMENT_REFERENCE = "DocumentReference"
    CARE_PLAN = "CarePlan"


class LOINC_CODES:
    """Standard LOINC codes for respiratory observations."""
    # Breath sounds
    BREATH_SOUNDS = "59285-3"  # Breath sounds Auscultation
    CRACKLES = "253671-7"      # Crackles Auscultation
    WHEEZES = "253672-5"       # Wheezes Auscultation

    # CXR
    CHEST_XRAY = "36627-0"     # Chest X-ray
    CARDIO_THORACIC_RATIO = "8302-2"  # Cardiothoracic ratio
    LUNG_FIELD = "39806-6"     # Lung field finding

    # Spirometry
    FVC = "19900-8"            # Forced vital capacity
    FEV1 = "19905-7"           # Forced expiratory volume in 1 second
    FEV1_FVC = "19898-4"       # FEV1/FVC ratio
    FEF25_75 = "19914-9"       # Forced expiratory flow 25-75%
    PEF = "19916-4"            # Peak expiratory flow
    TLC = "19904-0"            # Total lung capacity
    RV = "19903-2"             # Residual volume
    DLCO = "20565-6"           # Diffusing capacity

    # CT
    CT_LUNG_PARENCHYMA = "37441-3"  # CT Lung parenchyma WO contrast
    CT_CHEST = "24627-2"            # CT Chest
    EMPHYSEMA_COPD_MDS = "45670-7"  # Emphysema or COPD [Minimum Data Set]

    # Polysomnography
    POLYSOMNOGRAPHY = "28633-6"   # Polysomnography (sleep) study
    SLEEP_DURATION = "93832-4"    # Sleep duration
    TIME_IN_BED = "103213-5"      # Duration in bed
    DEEP_SLEEP_DURATION = "93831-6"
    LIGHT_SLEEP_DURATION = "93830-8"
    REM_SLEEP_DURATION = "93829-0"
    AWAKE_DURATION = "103210-1"
    SLEEP_LATENCY = "103212-7"    # Duration of falling asleep

    # Patterns
    OBSTRUCTIVE_PATTERN = "266937-2"
    RESTRICTIVE_PATTERN = "266938-0"


#: Code system for the measurements that have no widely used LOINC code.
#:
#: The quantitative CT indices (LAV%, GG%, mean lung attenuation, CT lung
#: volume) and the sleep efficiency have no established LOINC term. Rather
#: than inventing a LOINC code, they are filed under a local code system
#: that is documented in the resource itself. Everything else uses LOINC or
#: SNOMED CT.
LOCAL_CODE_SYSTEM = "http://stethos.local/CodeSystem"


class LOCAL_CODES:
    """Stethos-local codes for measurements LOINC does not cover."""

    LAV_PERCENT = "ct-quant-lav-percent"
    GG_PERCENT = "ct-quant-gg-percent"
    SOLID_PERCENT = "ct-quant-solid-percent"
    MEAN_LUNG_HU = "ct-quant-mean-lung-hu"
    LUNG_VOLUME_ML = "ct-quant-lung-volume-ml"
    EMPHYSEMA_PATTERN = "ct-emphysema-pattern"
    EMPHYSEMA_SEVERITY = "ct-emphysema-severity"
    SLEEP_EFFICIENCY = "sleep-efficiency"
    SLEEP_STAGE_PERCENT = "sleep-stage-percent"
    SLEEP_STAGE_MINUTES = "sleep-stage-minutes"
    ADHERENCE_DOSES_TAKEN = "adherence-doses-taken"
    ADHERENCE_DOSES_DETECTED = "adherence-doses-detected"
    ADHERENCE_PEAK_FLOW = "adherence-peak-flow-lpm"
    PROGNOSTICATION_RISK_SCORE = "prognostication-risk-score"
    PROGNOSTICATION_SURVIVAL = "prognostication-survival-probability"
    CLASSICAL_NODULE_COUNT = "classical-nodule-count"
    CLASSICAL_NODULE_DIAMETER = "classical-nodule-diameter-mm"
    CLASSICAL_PI10 = "classical-airway-pi10-mm"
    CLASSICAL_AIRWAY_WALL = "classical-airway-wall-thickness-mm"
    CLASSICAL_RV_LV_RATIO = "classical-rv-lv-ratio"


class SNOMED_CODES:
    """SNOMED-CT codes for findings."""
    NORMAL_BREATH = "162140006"
    CRACKLES = "609282006"
    WHEEZE = "43127000"
    CONSOLIDATION = "233604007"
    EFFUSION = "60046008"
    ATELECTASIS = "19829001"
    PNEUMONIA = "233604007"
    COPD = "13645005"
    ASTHMA = "195967001"
    PULMONARY_FIBROSIS = "27967001"


@dataclass
class FHIRCoding:
    """FHIR Coding element."""
    system: str
    code: str
    display: str

    def to_dict(self) -> Dict[str, str]:
        return {"system": self.system, "code": self.code, "display": self.display}


@dataclass
class FHIRCodeableConcept:
    """FHIR CodeableConcept element."""
    coding: List[FHIRCoding]
    text: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {"coding": [c.to_dict() for c in self.coding]}
        if self.text:
            result["text"] = self.text
        return result


@dataclass
class FHIRQuantity:
    """FHIR Quantity element."""
    value: float
    unit: str
    system: str = "http://unitsofmeasure.org"
    code: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "system": self.system,
            "code": self.code
        }


def _measured(value: Any, unit: str = "", digits: int = 1) -> str:
    """A measured number with its unit, or the words *not measured*.

    A value that was not measured is **absent**, and the text of a
    summary has to say so: "N/A ml" reads like a measurement of nothing
    with a unit attached to it, and "0 ml" reads like a lung of zero.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{digits}f}{unit}"
    return "not measured"


def _gender_of(sex: Any) -> str:
    """The FHIR administrative gender of a recorded sex, or an empty string.

    The record of the patient holds what the clinician typed. Anything
    that is not one of the FHIR genders is **left out** rather than
    guessed: a gender that is wrong is worse than a gender that is
    missing.
    """
    if not isinstance(sex, str):
        return ""
    value = sex.strip().lower()
    if value in ("male", "m", "man"):
        return "male"
    if value in ("female", "f", "woman"):
        return "female"
    if value in ("other", "o"):
        return "other"
    return ""


class FHIRBundleBuilder:
    """Builds FHIR R4 bundles from Stethos inference results."""

    def __init__(self, patient_id: str, encounter_id: Optional[str] = None):
        self.patient_id = patient_id
        self.encounter_id = encounter_id or str(uuid.uuid4())
        self.entries = []

    def add_patient(self, demographics: Optional[Dict[str, Any]] = None) -> str:
        """Create the Patient the reports and the observations point at.

        The bundle has to carry the patient. A DiagnosticReport whose
        ``subject`` points at a ``Patient`` that is not in the bundle
        cannot be loaded into a FHIR server, and the record of the
        patient is what makes the bundle worth anything.

        What is carried is what the app actually knows:

        * the identifier,
        * the gender, when the record has one.

        The app does not collect a name — it is not a patient
        administration system — and it does not know the date of birth,
        only the age. A date of birth guessed from an age is a date of
        birth that is wrong, so there is none. The **age, the height and
        the weight are measurements**, so they go into the bundle as
        Observations and not as fields of the Patient.
        """
        demographics = demographics or {}
        patient: Dict[str, Any] = {
            "resourceType": "Patient",
            "id": self.patient_id,
            "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Patient"]},
        }

        gender = _gender_of(demographics.get("sex"))
        if gender:
            patient["gender"] = gender

        self.entries.insert(0, {"resource": patient, "fullUrl": f"urn:uuid:{self.patient_id}"})
        return self.patient_id

    def add_encounter(
        self,
        started_at: Optional[datetime] = None,
        kind: str = "AMB",
    ) -> str:
        """Create the Encounter the reports and the observations point at.

        Same reason as the Patient: the reference has to resolve. The
        encounter is **ambulatory** — a workstation at a desk — and it is
        ``finished``, because the export is written after the work.
        """
        started = started_at or datetime.now(timezone.utc)
        encounter = {
            "resourceType": "Encounter",
            "id": self.encounter_id,
            "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Encounter"]},
            "status": "finished",
            "class": {
                "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                "code": kind,
                "display": "ambulatory",
            },
            "subject": {"reference": f"Patient/{self.patient_id}"},
            "period": {"start": _fhir_instant(started)},
        }
        self.entries.insert(1, {"resource": encounter, "fullUrl": f"urn:uuid:{self.encounter_id}"})
        return self.encounter_id

    def add_patient_observations(
        self,
        demographics: Optional[Dict[str, Any]] = None,
        issued: Optional[datetime] = None,
    ) -> List[str]:
        """The body measurements of the patient, as Observations.

        The height, the weight and the body mass index are **measured**,
        so they are Observations of the patient with the standard LOINC
        codes — and they are the only numbers of the record that can be
        written down that way.
        """
        demographics = demographics or {}
        issued = issued or datetime.now(timezone.utc)
        obs_ids: List[str] = []

        height = demographics.get("height_cm")
        if isinstance(height, (int, float)) and height > 0:
            obs_ids.append(
                self._add_observation(
                    code=self._loinc("8302-2", "Body height"),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(height), "cm", "cm"),
                    category="vital-signs",
                )
            )

        weight = demographics.get("weight_kg")
        if isinstance(weight, (int, float)) and weight > 0:
            obs_ids.append(
                self._add_observation(
                    code=self._loinc("29463-7", "Body weight"),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(weight), "kg", "kg"),
                    category="vital-signs",
                )
            )

        bmi = demographics.get("bmi")
        if isinstance(bmi, (int, float)) and bmi > 0:
            obs_ids.append(
                self._add_observation(
                    code=self._loinc("39156-5", "Body mass index (BMI) [Ratio]"),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(bmi), "kg/m2", "kg/m2"),
                    category="vital-signs",
                )
            )

        return obs_ids

    def add_clinical_scores(
        self,
        records: List[Dict[str, Any]],
        issued: Optional[datetime] = None,
    ) -> List[str]:
        """Carry the derived clinical scores of the patient.

        A score is **not a measurement**. It is a published rule applied
        to the inputs of the patient, so the Observation carries the band,
        the inputs and the citation of the rule, and its note says
        *derived*. A rule that produced no number (an arterial blood gas,
        a GOLD group) is carried as a string, never as a zero.
        """
        records = list(records or [])
        if not records:
            return []
        issued = issued or datetime.now(timezone.utc)
        obs_ids: List[str] = []
        for record in records:
            result = record.get("result") or {}
            if not isinstance(result, dict) or not result:
                continue
            name = str(
                record.get("name")
                or result.get("name")
                or record.get("score_id")
                or "Clinical score"
            )
            score_id = str(record.get("score_id") or result.get("id") or "score")
            band = str(result.get("band") or record.get("band") or "")

            value_quantity = None
            value_string = None
            score_value = result.get("score")
            if isinstance(score_value, (int, float)):
                unit = str(result.get("score_unit") or "points")
                value_quantity = self._quantity(float(score_value), unit, unit)
            else:
                value_string = band or "not recorded"

            note_parts = [
                str(result.get("detail") or ""),
                f"Band: {band}" if band else "",
                "Derived from the published rule — not a measurement and not a "
                "treatment decision.",
            ]
            if result.get("citation"):
                note_parts.append(f"Rule: {result['citation']}")
            if record.get("inputs"):
                note_parts.append(
                    "Inputs: "
                    + json.dumps(
                        record["inputs"], sort_keys=True, ensure_ascii=False
                    )
                )
            obs_ids.append(
                self._add_observation(
                    code=self._local(f"clinical-score-{score_id}", name),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=value_quantity,
                    value_string=value_string,
                    category="survey",
                    note=" ".join(part for part in note_parts if part),
                )
            )
        return obs_ids

    def add_care_plan(
        self,
        intent: str,
        title: Optional[str] = None,
        author: Optional[str] = None,
        status: str = "active",
        created: Optional[datetime] = None,
    ) -> Optional[str]:
        """Create the CarePlan of the patient — when there is one.

        A care plan states clinical **intent**: what is going to be done
        for this patient and why. The app cannot infer intent, and a
        model that proposed a treatment would be making a clinical
        decision — so the plan is written by the clinician and this
        method only carries it.

        That is why the plan is **absent** when nobody wrote one: an
        empty CarePlan with a made-up activity would tell the reader of
        the bundle that somebody had planned something, and nobody had.

        What the resource carries: the intent as it was written, the
        title, who wrote it, the status of the plan and the moment it
        was made. It carries no activity, because an activity that
        nobody wrote down is not in the record either.
        """
        text = (intent or "").strip()
        if not text:
            return None

        made = created or datetime.now(timezone.utc)
        plan_id = str(uuid.uuid4())
        plan: Dict[str, Any] = {
            "resourceType": "CarePlan",
            "id": plan_id,
            "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/CarePlan"]},
            "status": status or "active",
            "intent": "plan",
            "description": text,
            "subject": {"reference": f"Patient/{self.patient_id}"},
            "encounter": {"reference": f"Encounter/{self.encounter_id}"},
            "created": _fhir_instant(made),
            "note": [
                {
                    "text": (
                        "Written by the clinician in Stethos. The app does "
                        "not infer clinical intent and does not add "
                        "activities to a plan."
                    )
                }
            ],
        }
        if title:
            plan["title"] = title
        if author:
            # The author is a person, and the bundle does not carry a
            # Practitioner resource — so the reference carries the name
            # and nothing else. A dangling reference to a resource that
            # is not in the bundle would be a reference that resolves to
            # nothing.
            plan["author"] = {"display": author}

        self.entries.append({"resource": plan, "fullUrl": f"urn:uuid:{plan_id}"})
        return plan_id

    def add_diagnostic_report(
        self,
        modality: str,
        result: Dict[str, Any],
        performer_id: str = "Stethos ML System",
        issued: Optional[datetime] = None
    ) -> str:
        """Create DiagnosticReport from modality result."""
        report_id = str(uuid.uuid4())
        issued = issued or datetime.now(timezone.utc)

        # Modality-specific coding
        modality_codes = {
            "breath": (LOINC_CODES.BREATH_SOUNDS, "Breath sounds auscultation"),
            "cxr": (LOINC_CODES.CHEST_XRAY, "Chest X-ray"),
            "spirometry": (LOINC_CODES.FVC, "Spirometry"),
            "fusion": ("95416-6", "Multimodal respiratory risk assessment"),
            "ct_emphysema": (
                LOINC_CODES.CT_LUNG_PARENCHYMA,
                "CT Lung parenchyma WO contrast",
            ),
            "ct_quant": (
                LOINC_CODES.CT_LUNG_PARENCHYMA,
                "CT Lung parenchyma WO contrast",
            ),
            "sleep_staging": (
                LOINC_CODES.POLYSOMNOGRAPHY,
                "Polysomnography (sleep) study",
            ),
        }

        code, display = modality_codes.get(modality, ("82575-2", "Respiratory assessment"))

        # Build conclusion text
        conclusion = self._build_conclusion(modality, result)

        report = {
            "resourceType": "DiagnosticReport",
            "id": report_id,
            "meta": {
                "profile": ["http://hl7.org/fhir/StructureDefinition/DiagnosticReport"]
            },
            "status": "final",
            "category": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                    "code": "RAD" if modality in ("cxr", "ct_emphysema", "ct_quant") else "PULM",
                    "display": "Radiology" if modality in ("cxr", "ct_emphysema", "ct_quant") else "Pulmonary"
                }]
            }],
            "code": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": code,
                    "display": display
                }]
            },
            "subject": {"reference": f"Patient/{self.patient_id}"},
            "encounter": {"reference": f"Encounter/{self.encounter_id}"},
            "effectiveDateTime": _fhir_instant(issued),
            "issued": _fhir_instant(issued),
            "performer": [{"reference": f"Device/{performer_id}", "display": performer_id}],
            "conclusion": conclusion,
            "conclusionCode": self._build_conclusion_codes(modality, result),
            "result": self._build_observation_references(modality, result),
            "note": [{
                "text": (
                    "Generated by Stethos ML v1.0. Inference time: "
                    f"{result['inference_time_ms']}ms"
                    if isinstance(result.get("inference_time_ms"), (int, float))
                    and not isinstance(result.get("inference_time_ms"), bool)
                    else "Generated by Stethos ML v1.0. Inference time: not measured"
                )
            }]
        }

        if modality == "cxr" and "xray_image" in result.get("results", {}):
            # Add imaging study reference
            report["imagingStudy"] = [{
                "reference": f"ImagingStudy/{uuid.uuid4()}",
                "display": "Chest X-ray"
            }]

        if modality in ("ct_emphysema", "ct_quant", "sleep_staging"):
            report["imagingStudy"] = [{
                "reference": f"ImagingStudy/{uuid.uuid4()}",
                "display": {
                    "ct_emphysema": "CT chest",
                    "ct_quant": "CT chest",
                    "sleep_staging": "Polysomnography",
                }.get(modality, "Imaging study"),
            }]

        self.entries.append({"resource": report, "fullUrl": f"urn:uuid:{report_id}"})
        return report_id

    def add_observations(
        self,
        modality: str,
        result: Dict[str, Any],
        issued: Optional[datetime] = None
    ) -> List[str]:
        """Create individual Observation resources for each finding."""
        issued = issued or datetime.now(timezone.utc)
        obs_ids = []

        if modality == "breath":
            obs_ids.extend(self._breath_observations(result, issued))
        elif modality == "cxr":
            obs_ids.extend(self._cxr_observations(result, issued))
        elif modality == "spirometry":
            obs_ids.extend(self._spirometry_observations(result, issued))
        elif modality == "ct_emphysema":
            obs_ids.extend(self._ct_emphysema_observations(result, issued))
        elif modality == "ct_quant":
            obs_ids.extend(self._ct_quant_observations(result, issued))
        elif modality == "sleep_staging":
            obs_ids.extend(self._sleep_staging_observations(result, issued))
        elif modality == "adherence":
            obs_ids.extend(self._adherence_observations(result, issued))
        elif modality == "prognostication":
            obs_ids.extend(self._prognostication_observations(result, issued))
        elif modality == "classical_cv":
            obs_ids.extend(self._classical_cv_observations(result, issued))

        return obs_ids

    # -- helpers ------------------------------------------------------------

    def _add_observation(
        self,
        code: Dict[str, str],
        subject_id: str,
        encounter_id: str,
        issued: datetime,
        value_quantity: Optional[Dict[str, Any]] = None,
        value_codeable: Optional[Dict[str, Any]] = None,
        value_string: Optional[str] = None,
        category: str = "imaging",
        interpretation: Optional[Dict[str, str]] = None,
        note: Optional[str] = None,
        method: Optional[Dict[str, str]] = None,
    ) -> str:
        """Append one Observation resource and return its id."""
        obs_id = str(uuid.uuid4())
        obs: Dict[str, Any] = {
            "resourceType": "Observation",
            "id": obs_id,
            "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Observation"]},
            "status": "final",
            "category": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                    "code": category,
                    "display": category.replace("-", " ").title(),
                }]
            }],
            "code": {"coding": [code]},
            "subject": {"reference": f"Patient/{subject_id}"},
            "encounter": {"reference": f"Encounter/{encounter_id}"},
            "effectiveDateTime": _fhir_instant(issued),
            "issued": _fhir_instant(issued),
        }
        if value_quantity is not None:
            obs["valueQuantity"] = value_quantity
        if value_codeable is not None:
            obs["valueCodeableConcept"] = value_codeable
        if value_string is not None:
            obs["valueString"] = value_string
        if interpretation is not None:
            obs["interpretation"] = [{"coding": [interpretation]}]
        if method is not None:
            obs["method"] = {"coding": [method]}
        if note:
            obs["note"] = [{"text": note}]
        self.entries.append({"resource": obs, "fullUrl": f"urn:uuid:{obs_id}"})
        return obs_id

    @staticmethod
    def _quantity(value: float, unit: str, code: str = "") -> Dict[str, Any]:
        return {
            "value": float(value),
            "unit": unit,
            "system": "http://unitsofmeasure.org",
            "code": code or unit,
        }

    @staticmethod
    def _local(code: str, display: str) -> Dict[str, str]:
        return {"system": LOCAL_CODE_SYSTEM, "code": code, "display": display}

    @staticmethod
    def _loinc(code: str, display: str) -> Dict[str, str]:
        return {"system": "http://loinc.org", "code": code, "display": display}

    @staticmethod
    def _snomed(code: str, display: str) -> Dict[str, str]:
        return {"system": "http://snomed.info/sct", "code": code, "display": display}

    # -- CT emphysema -------------------------------------------------------

    def _ct_emphysema_observations(
        self, result: Dict[str, Any], issued: datetime
    ) -> List[str]:
        """The emphysema pattern and its severity."""
        r = result.get("results", {})
        obs_ids = []

        pattern = r.get("pattern")
        if pattern:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.EMPHYSEMA_PATTERN,
                        "Emphysema pattern on chest CT",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_codeable={
                        "coding": [self._snomed(SNOMED_CODES.COPD, "Emphysema")],
                        "text": str(pattern),
                    },
                    interpretation={
                        "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                        "code": "A",
                        "display": "Abnormal",
                    },
                    note=(
                        f"Model: {result.get('metadata', {}).get('model', 'ct_emphysema')}. "
                        "Automated pattern label on a single CT slice; confirm on the "
                        "full thin-section series."
                    ),
                    method=self._loinc(LOINC_CODES.CT_LUNG_PARENCHYMA, "CT Lung parenchyma WO contrast"),
                )
            )

        severity = r.get("severity")
        severity_label = r.get("severity_label")
        if severity is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.EMPHYSEMA_SEVERITY,
                        "Emphysema severity on chest CT (0-5)",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(severity), "score", "{score}"),
                    note=f"Severity label: {severity_label}",
                    method=self._loinc(LOINC_CODES.CT_LUNG_PARENCHYMA, "CT Lung parenchyma WO contrast"),
                )
            )

        confidence = r.get("confidence")
        if confidence is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        "ml-pattern-confidence", "Model probability for the predicted pattern"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(100.0 * float(confidence), "%", "%"),
                    note=(
                        "The probability the model gave to the pattern it chose. "
                        "It is the model's own number, not a clinical confidence: "
                        "nothing here was calibrated against an outcome."
                    ),
                )
            )

        return obs_ids

    # -- CT quantification --------------------------------------------------

    def _ct_quant_observations(
        self, result: Dict[str, Any], issued: datetime
    ) -> List[str]:
        """The quantitative CT indices: lung volume, LAV%, GG%, mean HU."""
        r = result.get("results", {})
        obs_ids = []
        method = self._loinc(
            LOINC_CODES.CT_LUNG_PARENCHYMA, "CT Lung parenchyma WO contrast"
        )

        lung_volume = r.get("lung_volume_ml")
        if lung_volume is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.LUNG_VOLUME_ML, "CT-derived lung volume"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(lung_volume), "mL", "mL"),
                    method=method,
                )
            )

        lav = r.get("lav_percent")
        if lav is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.LAV_PERCENT,
                        "Percent low attenuation volume in the lung (below -950 HU)",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(lav), "%", "%"),
                    note=(
                        "LAV% - the emphysema index. Thresholded on the native 1 mm "
                        "voxels inside the predicted lung mask."
                    ),
                    method=method,
                )
            )

        gg = r.get("gg_percent")
        if gg is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.GG_PERCENT,
                        "Percent ground-glass volume in the lung (-700 to -250 HU)",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(gg), "%", "%"),
                    note="GG% - the ground-glass burden.",
                    method=method,
                )
            )

        solid = r.get("solid_percent")
        if solid is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.SOLID_PERCENT,
                        "Percent solid-attenuation volume in the lung (at or above -250 HU)",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(solid), "%", "%"),
                    method=method,
                )
            )

        mean_hu = r.get("mean_hu")
        if mean_hu is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.MEAN_LUNG_HU, "Mean lung attenuation"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(mean_hu), "HU", "[hnsf'U]"),
                    note="Mean attenuation of the lung parenchyma.",
                    method=method,
                )
            )

        return obs_ids

    # -- Sleep staging ------------------------------------------------------

    def _sleep_staging_observations(
        self, result: Dict[str, Any], issued: datetime
    ) -> List[str]:
        """Sleep duration, efficiency and the stage distribution."""
        r = result.get("results", {})
        summary = r.get("summary", {})
        obs_ids = []

        total_minutes = summary.get("total_sleep_time_minutes")
        if total_minutes is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._loinc(LOINC_CODES.SLEEP_DURATION, "Sleep duration"),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(
                        float(total_minutes) / 60.0, "h", "h"
                    ),
                    category="vital-signs",
                    method=self._loinc(
                        LOINC_CODES.POLYSOMNOGRAPHY, "Polysomnography (sleep) study"
                    ),
                )
            )

        efficiency = summary.get("sleep_efficiency_percent")
        if efficiency is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.SLEEP_EFFICIENCY, "Sleep efficiency"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(efficiency), "%", "%"),
                    category="vital-signs",
                    note="Total sleep time as a percentage of the analysed recording time.",
                    method=self._loinc(
                        LOINC_CODES.POLYSOMNOGRAPHY, "Polysomnography (sleep) study"
                    ),
                )
            )

        stage_minutes = summary.get("stage_minutes", {})
        stage_percent = summary.get("stage_percent", {})
        stage_codes = {
            "W": self._loinc(LOINC_CODES.AWAKE_DURATION, "Awakening duration"),
            "N1": self._local("sleep-stage-n1", "N1 sleep stage duration"),
            "N2": self._loinc(LOINC_CODES.LIGHT_SLEEP_DURATION, "Light sleep duration"),
            "N3": self._loinc(LOINC_CODES.DEEP_SLEEP_DURATION, "Deep sleep duration"),
            "REM": self._loinc(LOINC_CODES.REM_SLEEP_DURATION, "REM sleep duration"),
        }
        for stage, minutes in stage_minutes.items():
            if minutes is None:
                continue
            code = stage_codes.get(stage) or self._local(
                LOCAL_CODES.SLEEP_STAGE_MINUTES, f"{stage} sleep stage duration"
            )
            # The share of the recording was not measured for every
            # stage; a stage that accounts for 0 % of the recording is a
            # measurement, and the note may not invent one.
            share = stage_percent.get(stage)
            if isinstance(share, (int, float)) and not isinstance(share, bool):
                share_text = f"{stage} accounted for {share:.1f} % of the recording."
            else:
                share_text = f"The share of the recording was not reported for {stage}."
            obs_ids.append(
                self._add_observation(
                    code=code,
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(minutes), "min", "min"),
                    category="vital-signs",
                    note=share_text,
                    method=self._loinc(
                        LOINC_CODES.POLYSOMNOGRAPHY, "Polysomnography (sleep) study"
                    ),
                )
            )

        return obs_ids

    # -- Inhaler adherence --------------------------------------------------

    def _adherence_observations(
        self, result: Dict[str, Any], issued: datetime
    ) -> List[str]:
        """The doses detected, the doses taken and the mean peak flow."""
        r = result.get("results", {})
        obs_ids = []
        method = self._local("adherence-method", "DPI-Watch acoustic dose detection")

        detected = r.get("doses_detected")
        if detected is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.ADHERENCE_DOSES_DETECTED, "Inhaler actuations detected"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(detected), "1", "1"),
                    note="Actuations heard by the acoustic detector in the recording.",
                    method=method,
                )
            )

        taken = r.get("doses_taken")
        if taken is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.ADHERENCE_DOSES_TAKEN,
                        "Inhaler inhalations heard after an actuation",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(taken), "1", "1"),
                    note=(
                        "An actuation followed by an inhalation within the dose "
                        "window. The model hears the sounds of the session; it "
                        "cannot tell whether the drug was inhaled."
                    ),
                    method=method,
                )
            )

        peak_flow = r.get("mean_peak_flow_lpm")
        if peak_flow is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.ADHERENCE_PEAK_FLOW, "Mean peak inspiratory flow"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(peak_flow), "L/min", "L/min"),
                    note=(
                        "Mean peak inspiratory flow of the recorded inhalations, "
                        "in litres per minute. The estimate needs a calibrated "
                        "recording device."
                    ),
                    method=method,
                )
            )

        return obs_ids

    # -- Survival prognostication -------------------------------------------

    def _prognostication_observations(
        self, result: Dict[str, Any], issued: datetime
    ) -> List[str]:
        """The risk score and the survival probabilities."""
        r = result.get("results", {})
        obs_ids = []
        method = self._local(
            "prognostication-method", "DeepSurv / Cox proportional hazards (NSCLC)"
        )

        score = r.get("risk_score")
        if score is not None:
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.PROGNOSTICATION_RISK_SCORE, "Survival risk score"
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(float(score), "1", "1"),
                    note=(
                        "Higher means a higher hazard. The band "
                        f"({r.get('risk_band') or 'not measured'}) is a reporting aid, "
                        "not a calibrated probability."
                    ),
                    method=method,
                )
            )

        survival = r.get("survival_probability", {}) or {}
        for horizon in ("1_year", "2_year", "5_year"):
            probability = survival.get(horizon)
            if probability is None:
                continue
            years = horizon.split("_")[0]
            obs_ids.append(
                self._add_observation(
                    code=self._local(
                        LOCAL_CODES.PROGNOSTICATION_SURVIVAL,
                        f"Estimated {years}-year survival probability",
                    ),
                    subject_id=self.patient_id,
                    encounter_id=self.encounter_id,
                    issued=issued,
                    value_quantity=self._quantity(
                        100.0 * float(probability), "%", "%"
                    ),
                    note=(
                        "Kaplan-Meier estimate of the survival probability at "
                        f"{years} year(s) from the Cox model."
                    ),
                    method=method,
                )
            )

        return obs_ids

    # -- Classical CT measurements ------------------------------------------

    def _classical_cv_observations(
        self, result: Dict[str, Any], issued: datetime
    ) -> List[str]:
        """The rule-based CT measurements: nodules, airways, RV/LV ratio."""
        r = result.get("results", {})
        obs_ids = []
        analysis = r.get("analysis")
        method = self._loinc(
            LOINC_CODES.CT_LUNG_PARENCHYMA, "CT Lung parenchyma WO contrast"
        )

        if analysis == "nodule":
            count = r.get("nodule_count")
            if count is not None:
                obs_ids.append(
                    self._add_observation(
                        code=self._local(
                            LOCAL_CODES.CLASSICAL_NODULE_COUNT, "Pulmonary nodule count"
                        ),
                        subject_id=self.patient_id,
                        encounter_id=self.encounter_id,
                        issued=issued,
                        value_quantity=self._quantity(float(count), "1", "1"),
                        note=(
                            "Connected-component detection inside the lung with "
                            "the Fleischner size criteria. Every finding has to "
                            "be confirmed on the images."
                        ),
                        method=method,
                    )
                )

            for nodule in (r.get("nodules") or [])[:5]:
                diameter = nodule.get("diameter_mm")
                if diameter is None:
                    continue
                obs_ids.append(
                    self._add_observation(
                        code=self._local(
                            LOCAL_CODES.CLASSICAL_NODULE_DIAMETER,
                            "Pulmonary nodule equivalent diameter",
                        ),
                        subject_id=self.patient_id,
                        encounter_id=self.encounter_id,
                        issued=issued,
                        value_quantity=self._quantity(
                            float(diameter), "mm", "mm"
                        ),
                        note=(
                            f"Equivalent-sphere diameter of a detected nodule; "
                            f"mean attenuation "
                            f"{_measured(nodule.get('mean_hu'), ' HU', 0)}, "
                            f"volume {_measured(nodule.get('volume_ml'), ' ml', 1)}."
                        ),
                        method=method,
                    )
                )

        elif analysis == "airway":
            pi10 = r.get("pi10")
            if pi10 is not None:
                obs_ids.append(
                    self._add_observation(
                        code=self._local(
                            LOCAL_CODES.CLASSICAL_PI10, "Airway Pi10"
                        ),
                        subject_id=self.patient_id,
                        encounter_id=self.encounter_id,
                        issued=issued,
                        value_quantity=self._quantity(float(pi10), "mm", "mm"),
                        note=(
                            "Mean diameter of the airways with a diameter of "
                            "3 to 10 mm."
                        ),
                        method=method,
                    )
                )

            wall = r.get("wall_thickness_mm")
            if wall is not None:
                obs_ids.append(
                    self._add_observation(
                        code=self._local(
                            LOCAL_CODES.CLASSICAL_AIRWAY_WALL,
                            "Airway wall thickness",
                        ),
                        subject_id=self.patient_id,
                        encounter_id=self.encounter_id,
                        issued=issued,
                        value_quantity=self._quantity(float(wall), "mm", "mm"),
                        note="Mean thickness of the airway wall around the lumen.",
                        method=method,
                    )
                )

        elif analysis == "embolism":
            ratio = r.get("rv_lv_ratio")
            if ratio is not None:
                obs_ids.append(
                    self._add_observation(
                        code=self._local(
                            LOCAL_CODES.CLASSICAL_RV_LV_RATIO,
                            "Right ventricle to left ventricle area ratio",
                        ),
                        subject_id=self.patient_id,
                        encounter_id=self.encounter_id,
                        issued=issued,
                        value_quantity=self._quantity(float(ratio), "1", "1"),
                        note=(
                            "The RV/LV area ratio of a contrast CT. A ratio "
                            "above 1 is the sign of a right-ventricular "
                            "pressure overload; it does not localise an embolus."
                        ),
                        method=method,
                    )
                )

        return obs_ids

    def _breath_observations(self, result: Dict[str, Any], issued: datetime) -> List[str]:
        obs_ids = []
        r = result.get("results", {})
        pred = r.get("prediction", "normal")

        # Main breath sound observation
        obs_id = str(uuid.uuid4())
        obs = {
            "resourceType": "Observation",
            "id": obs_id,
            "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Observation"]},
            "status": "final",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "vital-signs", "display": "Vital Signs"}]}],
            "code": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": LOINC_CODES.BREATH_SOUNDS,
                    "display": "Breath sounds Auscultation"
                }]
            },
            "subject": {"reference": f"Patient/{self.patient_id}"},
            "encounter": {"reference": f"Encounter/{self.encounter_id}"},
            "effectiveDateTime": _fhir_instant(issued),
            "issued": _fhir_instant(issued),
            "valueCodeableConcept": {
                "coding": [{
                    "system": "http://snomed.info/sct",
                    "code": SNOMED_CODES.NORMAL_BREATH if pred == "normal" else (SNOMED_CODES.CRACKLES if "crackle" in pred else SNOMED_CODES.WHEEZE),
                    "display": pred.capitalize()
                }]
            },
            "interpretation": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                    "code": "N" if pred == "normal" else "A",
                    "display": "Normal" if pred == "normal" else "Abnormal"
                }]
            }],
            # The probability that was not computed is absent, not 0 %.
            "note": [{"text": (
                f"Probability: {r.get('probabilities', {}).get(pred):.1%} "
                "(the model's own, not a clinical confidence)"
                if r.get("probabilities", {}).get(pred) is not None
                else "Probability: not computed"
            )}]
        }
        self.entries.append({"resource": obs, "fullUrl": f"urn:uuid:{obs_id}"})
        obs_ids.append(obs_id)

        return obs_ids

    def _cxr_observations(self, result: Dict[str, Any], issued: datetime) -> List[str]:
        obs_ids = []
        r = result.get("results", {})

        # The note travels with every observation of this modality. Both
        # chest X-ray models were trained on synthetic radiographs, so an
        # Observation of a finding without it would state a reading of
        # the film that nobody made.
        note = r.get("clinical_note") or (
            "Both chest X-ray models were trained on synthetic radiographs "
            "and have never seen a real patient. The findings and the "
            "measurements are what the networks make of the image, not a "
            "reading of it: they exercise the workstation and they are not "
            "clinical."
        )

        # Pathologies
        for pathology, prob in r.get("pathologies", {}).items():
            if prob > 0.5:
                obs_id = str(uuid.uuid4())
                obs = {
                    "resourceType": "Observation",
                    "id": obs_id,
                    "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Observation"]},
                    "status": "final",
                    "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "imaging", "display": "Imaging"}]}],
                    "code": {
                        "coding": [{
                            "system": "http://loinc.org",
                            "code": LOINC_CODES.CHEST_XRAY,
                            "display": "Chest X-ray finding"
                        }]
                    },
                    "subject": {"reference": f"Patient/{self.patient_id}"},
                    "encounter": {"reference": f"Encounter/{self.encounter_id}"},
                    "effectiveDateTime": _fhir_instant(issued),
                    "valueCodeableConcept": {
                        "coding": [{
                            "system": "http://snomed.info/sct",
                            "code": self._pathology_to_snomed(pathology),
                            "display": pathology
                        }]
                    },
                    "interpretation": [{
                        "coding": [{
                            "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                            "code": "A",
                            "display": "Abnormal"
                        }]
                    }],
                    "note": [
                        {"text": f"Probability: {prob:.1%}"},
                        {"text": note},
                    ],
                }
                self.entries.append({"resource": obs, "fullUrl": f"urn:uuid:{obs_id}"})
                obs_ids.append(obs_id)

        # Measurements
        for meas, value in r.get("measurements", {}).items():
            if meas == "cardiothoracic_ratio":
                obs_id = str(uuid.uuid4())
                obs = {
                    "resourceType": "Observation",
                    "id": obs_id,
                    "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Observation"]},
                    "status": "final",
                    "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "imaging", "display": "Imaging"}]}],
                    "code": {
                        "coding": [{
                            "system": "http://loinc.org",
                            "code": LOINC_CODES.CARDIO_THORACIC_RATIO,
                            "display": "Cardiothoracic ratio"
                        }]
                    },
                    "subject": {"reference": f"Patient/{self.patient_id}"},
                    "encounter": {"reference": f"Encounter/{self.encounter_id}"},
                    "effectiveDateTime": _fhir_instant(issued),
                    "valueQuantity": {
                        "value": float(value),
                        "unit": "ratio",
                        "system": "http://unitsofmeasure.org",
                        "code": "ratio"
                    },
                    "note": [{"text": note}],
                }
                self.entries.append({"resource": obs, "fullUrl": f"urn:uuid:{obs_id}"})
                obs_ids.append(obs_id)

        return obs_ids

    def _spirometry_observations(self, result: Dict[str, Any], issued: datetime) -> List[str]:
        obs_ids = []
        r = result.get("results", {})

        # The parameters a spirometer measures, with their units.
        #
        # The Observations carry the **measured** values and only those.
        # The output of the regression head is an estimate from a model
        # that was trained on synthetic traces; writing it into a FHIR
        # Observation with a LOINC code for FVC would state it as a
        # measurement of this patient, and that is a clinical error that
        # no type checker sees.
        pft_mapping = {
            "FVC": (LOINC_CODES.FVC, "L", "L"),
            "FEV1": (LOINC_CODES.FEV1, "L", "L"),
            "FEV1_FVC": (LOINC_CODES.FEV1_FVC, "%", "%"),
            "FEF25_75": (LOINC_CODES.FEF25_75, "L/s", "L/s"),
            "PEF": (LOINC_CODES.PEF, "L/s", "L/s"),
        }

        measured = r.get("measured_values") or {}
        for param, (loinc, unit, unit_code) in pft_mapping.items():
            val = measured.get(param)
            if val is None:
                # Not measured: a parameter that was not measured is
                # missing, not zero, and it is not an Observation.
                continue
            value = float(val)
            if param == "FEV1_FVC":
                # The ratio is measured as a fraction (0.67); the unit
                # of the observation is per cent.
                value = value * 100.0
            obs_id = str(uuid.uuid4())
            obs = {
                "resourceType": "Observation",
                "id": obs_id,
                "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Observation"]},
                "status": "final",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "vital-signs", "display": "Vital Signs"}]}],
                "code": {
                    "coding": [{
                        "system": "http://loinc.org",
                        "code": loinc,
                        "display": param
                    }]
                },
                "subject": {"reference": f"Patient/{self.patient_id}"},
                "encounter": {"reference": f"Encounter/{self.encounter_id}"},
                "effectiveDateTime": _fhir_instant(issued),
                "valueQuantity": {
                    "value": value,
                    "unit": unit,
                    "system": "http://unitsofmeasure.org",
                    "code": unit_code
                },
                "interpretation": [{
                    "coding": [{
                        "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                        "code": self._interpret_pft(param, value),
                        "display": self._interpret_pft_display(param, value)
                    }]
                }]
            }
            self.entries.append({"resource": obs, "fullUrl": f"urn:uuid:{obs_id}"})
            obs_ids.append(obs_id)

        # The pattern.
        #
        # It comes from the model, not from the measurement, so the
        # observation says so: a reader of the bundle must not take it
        # for a clinical finding.
        pattern = r.get("pattern", "Normal")
        if pattern != "Normal":
            obs_id = str(uuid.uuid4())
            note = r.get("clinical_note") or (
                "The obstruction pattern comes from a model that was trained "
                "on synthetic pulmonary function traces. It is not clinically "
                "validated."
            )
            obs = {
                "resourceType": "Observation",
                "id": obs_id,
                "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Observation"]},
                "status": "final",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "vital-signs", "display": "Vital Signs"}]}],
                "code": {
                    "coding": [{
                        "system": "http://loinc.org",
                        "code": LOINC_CODES.OBSTRUCTIVE_PATTERN if "Obstructive" in pattern else LOINC_CODES.RESTRICTIVE_PATTERN,
                        "display": f"{pattern} pattern"
                    }]
                },
                "subject": {"reference": f"Patient/{self.patient_id}"},
                "encounter": {"reference": f"Encounter/{self.encounter_id}"},
                "effectiveDateTime": _fhir_instant(issued),
                "valueCodeableConcept": {
                    "coding": [{
                        "system": "http://snomed.info/sct",
                        "code": self._pattern_to_snomed(pattern),
                        "display": pattern
                    }]
                },
                "note": [{"text": note}],
            }
            self.entries.append({"resource": obs, "fullUrl": f"urn:uuid:{obs_id}"})
            obs_ids.append(obs_id)

        return obs_ids

    def _build_conclusion(self, modality: str, result: Dict[str, Any]) -> str:
        """The conclusion of one modality, with its note behind it.

        Every modality writes a note that says what its numbers are and
        what they are not: the chest X-ray models were trained on
        synthetic radiographs, the breath classifier was trained on
        children, the spirometry pattern comes from synthetic traces. A
        conclusion that carries a finding without its note states a
        reading of the patient that nobody made — so the note is
        appended here, once, for every modality.
        """
        text = self._build_conclusion_text(modality, result)
        note = str((result.get("results") or {}).get("clinical_note") or "").strip()
        if not note or note in text:
            return text
        return f"{text} {note}"

    def _build_conclusion_text(self, modality: str, result: Dict[str, Any]) -> str:
        r = result.get("results", {})

        if modality == "breath":
            pred = r.get("prediction", "normal")
            prob = r.get("probabilities", {}).get(pred)
            # The probability that was not computed is absent, not 0 %.
            confidence = f" ({prob:.1%} probability)" if prob is not None else ""
            return f"Breath sound analysis: {pred.capitalize()} detected{confidence}. {r.get('interpretation', '')}"

        elif modality == "cxr":
            findings = r.get("positive_findings")
            # Both chest X-ray models were trained on synthetic
            # radiographs. The summary says so, so that a reader of the
            # record does not take the finding for a reading of the film.
            caveat = (
                " Both chest X-ray models were trained on synthetic "
                "radiographs and have never seen a real patient, so this "
                "is not a clinical finding."
            )
            ctr = r.get("measurements", {}).get("cardiothoracic_ratio")
            ctr_text = f"{ctr:.2f}" if isinstance(ctr, (int, float)) else "not measured"
            if not isinstance(findings, list):
                # The findings were not computed.  "No significant
                # findings" would be a reading of the film that nobody
                # made.
                return "Chest X-ray: findings not measured." + caveat
            if findings:
                return (
                    f"Chest X-ray: {len(findings)} finding(s) - "
                    f"{', '.join(findings[:3])}{'...' if len(findings) > 3 else ''}. "
                    f"CTR: {ctr_text}."
                    f"{caveat}"
                )
            return "Chest X-ray: No significant findings detected." + caveat

        elif modality == "spirometry":
            pattern = r.get("pattern", "Normal")
            gold = r.get("gold_stage", "")
            ratio = r.get("fev1_fvc_ratio")
            # The measured ratio is a measurement; the pattern is the
            # output of a model that was trained on synthetic traces.
            # The conclusion says which is which — and it does not call
            # the estimate of the model a measurement.
            ratio_text = (
                f"{ratio * 100:.1f} %"
                if isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
                else "not measured"
            )
            return (
                f"Spirometry: measured FEV1/FVC {ratio_text}. "
                f"Model's pattern: {pattern}{f' ({gold})' if gold else ''} "
                f"- not clinically validated."
            )

        elif modality == "fusion":
            risk = r.get("fused_results", {}).get("risk_level")
            expl = r.get("explanation", "")
            if not risk:
                # The shipped fusion head was never trained, so it produced
                # no risk assessment. The summary must not invent one.
                return (
                    "Multimodal fusion: no finding. The fusion head was never "
                    "trained, so it produced no risk assessment."
                )
            return f"Multimodal fusion risk: {risk}. {expl}"

        elif modality == "ct_emphysema":
            confidence = r.get("confidence")
            # The probability that was not computed is absent, not 0 %.
            confidence_text = (
                f" ({confidence:.0%} probability)" if confidence is not None else ""
            )
            return (
                f"CT emphysema: {r.get('pattern') or 'not measured'} pattern, severity "
                f"{r.get('severity_label') or 'not reported'}{confidence_text}. "
                "Confirm on the full thin-section series."
            )

        elif modality == "ct_quant":
            # The lung volume is absent when the scan cuts the lung: the
            # summary says that instead of writing "N/A ml".
            volume = r.get("lung_volume_ml")
            volume_text = (
                f"lung volume {volume} ml"
                if volume is not None
                else "lung volume not reported (the scan cuts the lung)"
            )
            return (
                f"Quantitative CT: {volume_text}, "
                f"LAV {_measured(r.get('lav_percent'), ' %')}, "
                f"GG {_measured(r.get('gg_percent'), ' %')}, "
                f"mean attenuation {_measured(r.get('mean_hu'), ' HU', 0)}. "
                "Review against the original images before reporting."
            )

        elif modality == "sleep_staging":
            summary = r.get("summary", {})
            return (
                f"Sleep staging: {_measured(summary.get('total_sleep_time_minutes'), ' min')} asleep, "
                f"efficiency {_measured(summary.get('sleep_efficiency_percent'), ' %')}. "
                "Confirm against the full polysomnogram."
            )

        elif modality == "adherence":
            # The absolute peak flow depends on the microphone gain of the
            # device: without a calibration there is no flow to report,
            # and the summary says so instead of writing "N/A L/min".
            flow = r.get("mean_peak_flow_lpm")
            flow_text = (
                f"Mean peak flow {flow} L/min."
                if isinstance(flow, (int, float)) and not isinstance(flow, bool)
                else "No absolute peak flow: the recording is not calibrated."
            )
            # The session in the sentence the sidecar wrote.  The count is
            # of the sounds the model heard, and the rule that produced
            # it travels with it: "doses taken" would claim that the drug
            # was inhaled, and the recording cannot say that.
            status = str(r.get("adherence_status") or "").strip()
            status_text = status if status else "the session was not measured"
            rule = str(r.get("doses_taken_rule") or "").strip()
            return (
                f"Inhaler session: {status_text} "
                f"Inhalations heard after an actuation: "
                f"{_measured(r.get('doses_taken'), digits=0)} of "
                f"{_measured(r.get('doses_detected'), digits=0)} detected "
                f"actuations. "
                + (f"{rule} " if rule else "")
                + f"{flow_text}"
            )

        elif modality == "prognostication":
            survival = r.get("survival_probability", {}) or {}
            one_year = survival.get("1_year")
            # The model could not answer: the summary says so and states
            # no risk. "unknown risk" would read like a risk level.
            if r.get("available") is False:
                return (
                    "Survival prognosis: not available - the model could not "
                    "answer for this input."
                )
            percentile = r.get("risk_percentile")
            percentile_text = (
                f", {float(percentile):.0%} of the training cohort"
                if isinstance(percentile, (int, float))
                else ""
            )
            score = r.get("risk_score")
            score_text = (
                f" (score {score}{percentile_text})"
                if isinstance(score, (int, float)) and not isinstance(score, bool)
                else ""
            )
            return (
                f"Survival prognosis: {r.get('risk_band') or 'not measured'} risk"
                f"{score_text}"
                + (
                    f", estimated 1-year survival {float(one_year):.0%}."
                    if one_year is not None
                    else "."
                )
                + " The estimate comes from a Cox model; it is not a "
                "prediction of an individual outcome."
            )

        elif modality == "classical_cv":
            analysis = r.get("analysis")
            if analysis == "nodule":
                largest = (r.get("nodules") or [{}])[0].get("diameter_mm")
                # A count that was never measured is absent, not zero: a
                # bundle that says "0 nodules" states a finding that was
                # never made.
                count = r.get("nodule_count")
                counted = "not measured" if count is None else f"{count} nodule(s)"
                return (
                    f"CT measurement: {counted} by "
                    "connected-component detection"
                    + (f", largest {largest} mm." if largest is not None else ".")
                    + " Confirm every finding on the images."
                )
            if analysis == "airway":
                return (
                    f"CT measurement: Pi10 {_measured(r.get('pi10'), ' mm', 2)}, "
                    f"airway wall {_measured(r.get('wall_thickness_mm'), ' mm', 2)}."
                )
            if analysis == "embolism":
                return (
                    f"CT measurement: RV/LV area ratio {_measured(r.get('rv_lv_ratio'), digits=3)} "
                    f"(threshold {r.get('threshold', 1.0)})."
                )
            return "CT measurement complete."

        return "Analysis complete."

    def _build_conclusion_codes(self, modality: str, result: Dict[str, Any]) -> List[Dict]:
        r = result.get("results", {})
        codes = []

        if modality == "breath":
            pred = r.get("prediction", "normal")
            if pred != "normal":
                codes.append({
                    "system": "http://snomed.info/sct",
                    "code": SNOMED_CODES.CRACKLES if "crackle" in pred else SNOMED_CODES.WHEEZE,
                    "display": pred.capitalize()
                })

        elif modality == "cxr":
            for finding in r.get("positive_findings", [])[:5]:
                codes.append({
                    "system": "http://snomed.info/sct",
                    "code": self._pathology_to_snomed(finding),
                    "display": finding
                })

        elif modality == "ct_emphysema":
            pattern = r.get("pattern")
            if pattern:
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.EMPHYSEMA_PATTERN,
                    "display": f"Emphysema: {pattern}"
                })

        elif modality == "ct_quant":
            severity = r.get("severity", {})
            if severity.get("emphysema") and severity.get("emphysema") != "none":
                codes.append({
                    "system": "http://snomed.info/sct",
                    "code": SNOMED_CODES.COPD,
                    "display": "Emphysema"
                })

        elif modality == "sleep_staging":
            summary = r.get("summary", {})
            if summary.get("sleep_efficiency_percent", 100) < 85:
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.SLEEP_EFFICIENCY,
                    "display": "Reduced sleep efficiency"
                })

        elif modality == "adherence":
            # The code is the **machine token** of the session, not the
            # sentence: a code that says "the patient did not inhale the
            # dose" is a diagnosis out of a recording.
            code = r.get("adherence_status_code")
            if code and code != "inhalation_after_actuation":
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.ADHERENCE_DOSES_TAKEN,
                    "display": f"Inhaler session: {code.replace('_', ' ')}"
                })

        elif modality == "prognostication":
            band = r.get("risk_band")
            if band and band.lower() in ("high", "very high"):
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.PROGNOSTICATION_RISK_SCORE,
                    "display": f"Survival risk: {band}"
                })

        elif modality == "classical_cv":
            analysis = r.get("analysis")
            if analysis == "nodule" and (r.get("nodule_count") or 0) > 0:
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.CLASSICAL_NODULE_COUNT,
                    "display": f"Pulmonary nodules detected: {r.get('nodule_count')}"
                })
            elif analysis == "airway" and r.get("bronchiectasis_criterion_met"):
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.CLASSICAL_AIRWAY_WALL,
                    "display": "Bronchiectasis criterion met"
                })
            elif analysis == "embolism" and r.get("rv_overloaded"):
                codes.append({
                    "system": LOCAL_CODE_SYSTEM,
                    "code": LOCAL_CODES.CLASSICAL_RV_LV_RATIO,
                    "display": "Right-ventricular overload (RV/LV > 1)"
                })

        # ``DiagnosticReport.conclusionCode`` is a list of **CodeableConcept**,
        # not a list of Coding. A bare Coding is not valid FHIR: the official
        # HAPI validator parses it as an unknown element and reports
        # "Unknown element 'system' found while parsing". The codes are
        # built as Codings above, because that is what they are, and they are
        # wrapped into their CodeableConcept once, here.
        return [{"coding": [code]} for code in codes]

    def _build_observation_references(self, modality: str, result: Dict[str, Any]) -> List[Dict]:
        # Return references to the observation resources
        return []  # Simplified - would reference created observations

    def _pathology_to_snomed(self, pathology: str) -> str:
        mapping = {
            "Atelectasis": "19829001",
            "Cardiomegaly": "3700000",
            "Consolidation": "233604007",
            "Edema": "46750008",
            "Effusion": "60046008",
            "Emphysema": "13645005",
            "Fibrosis": "27967001",
            "Hernia": "43913007",
            "Infiltration": "299509004",
            "Mass": "118939006",
            "Nodule": "31100000",
            "Pleural_Thickening": "26181000",
            "Pneumonia": "233604007",
            "Pneumothorax": "60046008"
        }
        return mapping.get(pathology, "118939006")

    def _pattern_to_snomed(self, pattern: str) -> str:
        mapping = {
            "Obstructive": "13645005",
            "Restrictive": "27967001",
            "Mixed": "13645005"
        }
        return mapping.get(pattern, "118939006")

    def _interpret_pft(self, param: str, value: float) -> str:
        # Simplified interpretation codes
        return "N"

    def _interpret_pft_display(self, param: str, value: float) -> str:
        return "Normal"

    def build_bundle(self) -> Dict[str, Any]:
        """Build the complete FHIR Bundle."""
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "id": str(uuid.uuid4()),
            "meta": {
                "lastUpdated": _fhir_instant(datetime.now(timezone.utc))
            },
            "entry": self.entries
        }

    def save_bundle(self, path: str) -> None:
        """Save bundle to file."""
        bundle = self.build_bundle()
        with open(path, 'w') as f:
            json.dump(bundle, f, indent=2)
        logger.info(f"Saved FHIR bundle to {path}")


class CDSHooksCardBuilder:
    """Build CDS Hooks cards for EHR integration."""

    @staticmethod
    def create_card(
        summary: str,
        detail: str,
        indicator: str = "info",
        source: str = "Stethos ML",
        links: Optional[List[Dict]] = None,
        suggestions: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:
        """Create a CDS Hooks card."""
        card = {
            "summary": summary,
            "detail": detail,
            "indicator": indicator,  # info, warning, critical
            "source": {"label": source},
        }
        if links:
            card["links"] = links
        if suggestions:
            card["suggestions"] = suggestions
        return card

    @classmethod
    def from_fusion_result(cls, fusion_result: Dict[str, Any], patient_id: str) -> Dict[str, Any]:
        """Create CDS Hooks response from fusion result.

        The shipped fusion head was never trained, so it produces no risk
        level.  Without one there is nothing to alert on and nothing to
        order: the card says that the fusion head has no answer instead of
        raising an alert that no measurement supports.
        """
        r = fusion_result.get("results", {}) if "results" in fusion_result else fusion_result
        risk = r.get("fused_results", {}).get("risk_level")
        explanation = r.get("explanation", "")

        if not risk:
            return {
                "cards": [cls.create_card(
                    summary="Multimodal Fusion: no finding",
                    detail=(
                        explanation
                        or "The fusion head was never trained, so it produced "
                        "no risk assessment. Read the individual modalities."
                    ),
                    indicator="info",
                    suggestions=[],
                )],
            }

        # Determine indicator
        indicator_map = {
            "Very High": "critical",
            "High": "warning",
            "Moderate": "warning",
            "Low": "info",
            "Very Low": "info"
        }
        indicator = indicator_map.get(risk, "info")

        # Build suggestions
        suggestions = []
        if risk in ["Very High", "High"]:
            suggestions.append({
                "label": "Order urgent chest CT",
                "uuid": str(uuid.uuid4()),
                "actions": [{
                    "type": "create",
                    "resource": {
                        "resourceType": "ServiceRequest",
                        "status": "active",
                        "intent": "order",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "24628-9", "display": "CT Chest"}]},
                        "subject": {"reference": f"Patient/{patient_id}"}
                    }
                }]
            })
            suggestions.append({
                "label": "Refer to pulmonology",
                "uuid": str(uuid.uuid4()),
                "actions": [{
                    "type": "create",
                    "resource": {
                        "resourceType": "ServiceRequest",
                        "status": "active",
                        "intent": "order",
                        "code": {"coding": [{"system": "http://snomed.info/sct", "code": "409053007", "display": "Referral to pulmonology"}]},
                        "subject": {"reference": f"Patient/{patient_id}"}
                    }
                }]
            })

        cards = [cls.create_card(
            summary=f"Multimodal Respiratory Risk: {risk}",
            detail=explanation or f"Fusion of breath sounds, CXR, and spirometry indicates {risk} risk.",
            indicator=indicator,
            suggestions=suggestions
        )]

        # Add modality-specific cards
        modalities = r.get("modalities", {}) if "modalities" in r else {}
        for mod_name, mod_output in modalities.items():
            if mod_output.get("success") and mod_output.get("results", {}):
                mod_cards = cls._modality_cards(mod_name, mod_output)
                cards.extend(mod_cards)

        return {"cards": cards}

    @staticmethod
    def _modality_cards(modality: str, result: Dict[str, Any]) -> List[Dict]:
        r = result.get("results", {})
        cards = []

        if modality == "cxr":
            findings = r.get("positive_findings", [])
            if findings:
                # Both chest X-ray models were trained on synthetic
                # radiographs, so the card says so. A card that reaches a
                # clinical workflow without this line would present the
                # output of a network that has never seen a patient as a
                # finding.
                cards.append(CDSHooksCardBuilder.create_card(
                    summary=f"CXR: {len(findings)} finding(s)",
                    detail=(
                        f"Positive findings: {', '.join(findings[:3])}. "
                        "Both chest X-ray models were trained on synthetic "
                        "radiographs and have never seen a real patient, so "
                        "this is not a clinical finding — the radiologist "
                        "still reads the film."
                    ),
                    indicator="warning" if any(f in ["Pneumonia", "Consolidation", "Mass"] for f in findings) else "info"
                ))

        elif modality == "spirometry":
            pattern = r.get("pattern", "Normal")
            if pattern != "Normal":
                ratio = r.get("fev1_fvc_ratio")
                ratio_text = (
                    f"{ratio * 100:.1f} %"
                    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
                    else "not measured"
                )
                gold = r.get("gold_stage")
                cards.append(CDSHooksCardBuilder.create_card(
                    summary=f"Spirometry: {pattern} pattern (model's estimate)",
                    detail=(
                        f"Measured FEV1/FVC: {ratio_text}. "
                        # The stage is the measured FEV1 against the
                        # reference value of the equations; without them
                        # there is no stage.
                        f"GOLD: {gold}" if gold else "GOLD: not available"
                        + ". "
                        "The pattern comes from a model trained on synthetic "
                        "traces and is not clinically validated."
                    ),
                    indicator="warning" if "Obstructive" in pattern else "info"
                ))

        return cards


def export_fhir_from_stethos(
    patient_id: str,
    modality_results: Dict[str, Any],
    fusion_result: Optional[Dict[str, Any]] = None,
    patient_context: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
    care_plan: Optional[Dict[str, Any]] = None,
    clinical_scores: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Export Stethos results as FHIR Bundle + CDS Hooks cards.

    Args:
        patient_id: Patient identifier
        modality_results: Dict of modality -> Stethos result
        fusion_result: Optional fusion result
        patient_context: Optional patient demographics
        output_path: Optional file path to save bundle
        care_plan: Optional care plan **written by the clinician**. It is
            carried into the bundle as a ``CarePlan``; without one the
            bundle has no CarePlan at all, because the app does not
            infer clinical intent.
    Returns:
        Dict with 'bundle' and 'cds_hooks' keys
    """
    builder = FHIRBundleBuilder(patient_id)

    issued = datetime.now(timezone.utc)

    # Nothing that failed is written down. A run that produced no result
    # produces no bundle: a bundle that holds a patient and nothing else
    # is not a report of anything.
    successful = {
        modality: result
        for modality, result in modality_results.items()
        if result.get("success")
    }
    if not successful and not (fusion_result and fusion_result.get("success")) and not clinical_scores:
        return {
            "bundle": builder.build_bundle(),
            "cds_hooks": CDSHooksCardBuilder.from_fusion_result(fusion_result or {}, patient_id),
        }

    # The patient and the encounter come first: every report and every
    # observation in the bundle points at them, and a reference that
    # does not resolve is a bundle a FHIR server cannot load.
    builder.add_patient(patient_context)
    builder.add_encounter(issued)
    builder.add_patient_observations(patient_context, issued)

    # The care plan of the clinician, when there is one.
    if care_plan:
        builder.add_care_plan(
            intent=str(care_plan.get("intent") or ""),
            title=care_plan.get("title"),
            author=care_plan.get("author"),
            status=str(care_plan.get("status") or "active"),
            created=issued,
        )

    # The clinical scores are derived values. They are carried after the
    # patient and the plan, and each one names its rule.
    builder.add_clinical_scores(clinical_scores or [], issued=issued)

    # Add modality diagnostic reports and observations
    for modality, result in successful.items():
        builder.add_diagnostic_report(modality, result, issued=issued)
        builder.add_observations(modality, result, issued=issued)

    # Add fusion report
    if fusion_result and fusion_result.get("success"):
        builder.add_diagnostic_report("fusion", fusion_result, issued=issued)

    # Build outputs
    bundle = builder.build_bundle()
    cds_hooks = CDSHooksCardBuilder.from_fusion_result(fusion_result or {}, patient_id)

    output = {"bundle": bundle, "cds_hooks": cds_hooks}

    if output_path:
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        logger.info(f"Exported FHIR + CDS Hooks to {output_path}")

    return output