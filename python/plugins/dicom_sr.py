"""A real DICOM Structured Report for the Stethos session.

The export used to write a JSON file with a ``.dcm`` extension and a note
that said the implementation was missing. A file with that extension is
read by a viewer as a DICOM object, so it has to be one.

This module writes a **Comprehensive SR** (SOP class 1.2.840.10008.5.1.4.1.1.88.33)
that follows the DICOM SR TID 1500 "Measurement Report" template closely
enough to be read by a standard viewer:

    root CONTAINER  "Imaging Measurement Report"
      CONTAINER       <one per modality>
        NUM / TEXT    <one per measurement>

The measurements are the numbers the models and rules produced, with the
units they were measured in. A NUM item carries the unit in its
measurement units sequence, so a viewer can display "4.2 mm" instead of
"4.2".

Everything is local: no template is fetched, no DICOM dictionary is
downloaded. ``pydicom`` ships the dictionary it needs.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional, Tuple

#: The SOP class of a Comprehensive Structured Report.
COMPREHENSIVE_SR_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.88.33"
EXPLICIT_VR_LITTLE_ENDIAN = "1.2.840.10008.1.2.1"
IMPLEMENTATION_CLASS_UID = "1.2.826.0.1.3680043.10.1337.1"

#: The private coding scheme for the Stethos-local concepts.
STETHOS_CODING_SCHEME = "99STETHOS"

#: The concept names used for the containers and the numeric items.
CONCEPT_IMAGING_MEASUREMENT_REPORT = ("126000", "DCM", "Imaging Measurement Report")
CONCEPT_MEASUREMENT = ("121006", "DCM", "Tracker Identifier")
CONCEPT_TEXT = ("121005", "DCM", "Tracker Unique Identifier")

#: The titles of the modalities in the report.
MODALITY_TITLES = {
    "breath": "Breath Sound Analysis",
    "cxr": "Chest X-ray Analysis",
    "spirometry": "Spirometry Analysis",
    "fusion": "Multimodal Fusion",
    "ct_emphysema": "CT Emphysema Analysis",
    "ct_quant": "CT Quantification",
    "sleep_staging": "Sleep Staging",
    "adherence": "Inhaler Adherence",
    "prognostication": "Survival Prognosis",
    "classical_cv": "CT Measurements (rule-based)",
}

#: The order the modalities appear in the report.
MODALITY_ORDER = list(MODALITY_TITLES)

#: The spirometry parameters a spirometer measures, with their units.
#: Only the parameters that are actually in the record are written out -
#: a parameter that was not measured is missing, not zero.
_SPIROMETRY_UNITS = (
    ("FVC", "L", "L"),
    ("FEV1", "L", "L"),
    ("FEV1_FVC", "", "1"),
    ("PEF", "L/s", "L/s"),
    ("FEF25", "L/s", "L/s"),
    ("FEF50", "L/s", "L/s"),
    ("FEF75", "L/s", "L/s"),
    ("FEF25_75", "L/s", "L/s"),
    ("PIF", "L/s", "L/s"),
    ("FIVC", "L", "L"),
)


def _now() -> Tuple[str, str]:
    now = datetime.datetime.now()
    return now.strftime("%Y%m%d"), now.strftime("%H%M%S.%f")[:13]


def _code(value: str, scheme: str, meaning: str):
    from pydicom.dataset import Dataset

    item = Dataset()
    item.CodeValue = value
    item.CodingSchemeDesignator = scheme
    item.CodeMeaning = meaning
    return item


def _text_item(text: str):
    """A TEXT content item."""
    from pydicom.dataset import Dataset

    item = Dataset()
    item.RelationshipType = "CONTAINS"
    item.ValueType = "TEXT"
    item.TextValue = str(text)
    return item


def _num_item(
    value: float,
    unit: str = "",
    units_code: Optional[str] = None,
    meaning: str = "",
):
    """A NUM content item with its measurement units."""
    from pydicom.dataset import Dataset

    item = Dataset()
    item.RelationshipType = "CONTAINS"
    item.ValueType = "NUM"
    if meaning:
        item.ConceptNameCodeSequence = [
            _code(CONCEPT_MEASUREMENT[0], CONCEPT_MEASUREMENT[1], meaning)
        ]

    measured = Dataset()
    measured.NumericValue = value
    # The units sequence is mandatory in a NUM item. A dimensionless
    # number uses the UCUM unity code.
    measured.MeasurementUnitsCodeSequence = [
        _code(units_code or "1", "UCUM", unit or "{ratio}")
    ]
    item.MeasuredValueSequence = [measured]
    return item


def _container(concept_code: str, scheme: str, meaning: str, children: List[Any]):
    """A CONTAINER content item."""
    from pydicom.dataset import Dataset

    item = Dataset()
    item.RelationshipType = "CONTAINS"
    item.ValueType = "CONTAINER"
    item.ConceptNameCodeSequence = [_code(concept_code, scheme, meaning)]
    item.ContinuityOfContent = "SEPARATE"
    if children:
        item.ContentSequence = children
    return item


def _measurements_for(modality: str, r: Dict[str, Any]) -> List[Any]:
    """The content items of one modality."""
    items: List[Any] = []

    def num(value: Any, unit: str, units_code: Optional[str], meaning: str) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            items.append(_num_item(float(value), unit, units_code, meaning))

    def percent(value: Any, meaning: str) -> None:
        """A fraction written out as a percentage.

        The plugins report the probability of the class they chose as a
        **fraction** - 0.87 for 87 %.  The NUM item of a DICOM document
        carries the number in the unit it names, so a percentage has to
        be scaled before it is written down: 0.87 with the unit "%"
        would read as 0.87 %.
        """
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            items.append(_num_item(100.0 * float(value), "%", "%", meaning))

    def text(value: Any, meaning: str) -> None:
        if value not in (None, "", [], {}):
            item = _text_item(value)
            item.ConceptNameCodeSequence = [
                _code(CONCEPT_TEXT[0], CONCEPT_TEXT[1], meaning)
            ]
            items.append(item)

    if modality == "breath":
        text(r.get("prediction"), "Predicted class")
        percent(r.get("confidence"), "Model probability for the predicted class")
    elif modality == "cxr":
        findings = r.get("positive_findings")
        # A list of findings that was not computed is not an empty list:
        # "none significant" says the film is normal, and that is a
        # clinical statement.
        if not isinstance(findings, list):
            text("not measured", "Positive findings")
        else:
            text(", ".join(findings) if findings else "none significant", "Positive findings")
        measurements = r.get("measurements") or {}
        num(measurements.get("cardiothoracic_ratio"), "", None, "Cardiothoracic ratio")
    elif modality == "spirometry":
        text(r.get("pattern"), "Pattern")
        text(r.get("gold_stage"), "GOLD stage")
        num(r.get("fev1_fvc_ratio"), "", None, "FEV1/FVC")
        # The values the spirometer measured.  They are the measurement;
        # the ones of the model are an estimate and belong in a different
        # place, not in the same list of numbers.
        measured = r.get("measured_values") or {}
        for name, unit, units_code in _SPIROMETRY_UNITS:
            if name in measured:
                num(measured[name], unit, units_code, name.replace("_", " "))
    elif modality == "fusion":
        fused = r.get("fused_results") or {}
        risk = fused.get("risk_level")
        if risk:
            text(risk, "Risk level")
        else:
            # The shipped fusion head was never trained, so it produced no
            # risk level. The SR says so instead of leaving it silent.
            text(
                "no finding - the fusion head was never trained",
                "Risk level",
            )
        text(r.get("explanation"), "Explanation")
    elif modality == "ct_emphysema":
        text(r.get("pattern"), "Emphysema pattern")
        text(r.get("severity_label"), "Severity")
        num(r.get("severity"), "", None, "Severity score")
        percent(r.get("confidence"), "Model probability for the predicted pattern")
    elif modality == "ct_quant":
        num(r.get("lung_volume_ml"), "mL", "mL", "Lung volume")
        num(r.get("lav_percent"), "%", "%", "Percent low attenuation volume")
        num(r.get("gg_percent"), "%", "%", "Percent ground-glass volume")
        num(r.get("solid_percent"), "%", "%", "Percent solid-attenuation volume")
        num(r.get("mean_hu"), "HU", "[hnsf'U]", "Mean lung attenuation")
    elif modality == "sleep_staging":
        text(r.get("stage_label") or r.get("stage"), "Stage")
        summary = r.get("summary") or {}
        num(summary.get("total_sleep_time_minutes"), "min", "min", "Total sleep time")
        num(summary.get("sleep_efficiency_percent"), "%", "%", "Sleep efficiency")
    elif modality == "adherence":
        # The session in the sentence the sidecar wrote.  A token like
        # "dose_not_inhaled" in a structured report is a claim about the
        # patient that the recording does not carry.
        text(r.get("adherence_status"), "Inhaler session")
        num(r.get("doses_detected"), "", None, "Actuations detected")
        num(r.get("doses_taken"), "", None, "Inhalations heard after an actuation")
        num(r.get("mean_peak_flow_lpm"), "L/min", "L/min", "Mean peak flow")
    elif modality == "prognostication":
        if r.get("available") is False:
            # The model could not answer: the report carries the reason
            # and no risk level, because a risk level that was never
            # computed is not a finding.
            text("not available", "Risk")
            text(r.get("reason"), "Note")
        else:
            text(r.get("risk_band"), "Risk band")
            num(r.get("risk_score"), "", None, "Risk score")
            percentile = r.get("risk_percentile")
            if isinstance(percentile, (int, float)) and not isinstance(percentile, bool):
                num(
                    100.0 * float(percentile),
                    "%",
                    "%",
                    "Percentile in the training cohort",
                )
            survival = r.get("survival_probability") or {}
            for horizon, probability in survival.items():
                if isinstance(probability, (int, float)):
                    num(
                        100.0 * float(probability),
                        "%",
                        "%",
                        f"Survival probability ({str(horizon).replace('_', ' ')})",
                    )
    elif modality == "classical_cv":
        text(r.get("analysis"), "Measurement")
        if r.get("analysis") == "nodule":
            num(r.get("nodule_count"), "", None, "Nodule count")
            for nodule in (r.get("nodules") or [])[:10]:
                if isinstance(nodule.get("diameter_mm"), (int, float)):
                    num(nodule["diameter_mm"], "mm", "mm", "Nodule equivalent diameter")
                if isinstance(nodule.get("mean_hu"), (int, float)):
                    num(nodule["mean_hu"], "HU", "[hnsf'U]", "Nodule mean attenuation")
        elif r.get("analysis") == "airway":
            num(r.get("pi10"), "mm", "mm", "Pi10")
            num(r.get("wall_thickness_mm"), "mm", "mm", "Airway wall thickness")
        elif r.get("analysis") == "embolism":
            num(r.get("rv_lv_ratio"), "", None, "RV/LV area ratio")
        text(r.get("reason"), "Note")

    # The note of the modality travels with the document.
    #
    # Every modality writes one, and every one of them says what the
    # numbers are and what they are not: the chest X-ray models were
    # trained on synthetic radiographs, the breath classifier was trained
    # on children, the spirometry pattern comes from synthetic traces. A
    # structured report that carries a finding without its note states a
    # reading of the patient that nobody made.
    note = r.get("clinical_note")
    if note:
        text(note, "Clinical note")

    return items


def build_dicom_sr(
    data: Dict[str, Any],
    output_path: str,
    modality_results: Optional[Dict[str, Any]] = None,
) -> str:
    """Write a Comprehensive SR for one Stethos session.

    Args:
        data: the report data (patient context, session results).
        output_path: where the DICOM file is written.
        modality_results: the results of the session, if the caller already
            has them separated from the rest of the payload.

    Returns:
        The path of the written file.
    """
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    if modality_results is None:
        from plugins.export import _collect_results

        modality_results = _collect_results(data)

    patient = data.get("patient_context", {}) or {}
    study_date, study_time = _now()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = COMPREHENSIVE_SR_SOP_CLASS_UID
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = IMPLEMENTATION_CLASS_UID
    file_meta.ImplementationVersionName = "STETHOS_1"

    sop_instance_uid = file_meta.MediaStorageSOPInstanceUID
    study_instance_uid = generate_uid()
    series_instance_uid = generate_uid()

    dataset = FileDataset(
        output_path, {}, file_meta=file_meta, preamble=b"\0" * 128
    )

    # The character set of the document.
    #
    # DICOM's default is ISO 8859-1, and the notes of the modalities are
    # written in plain English with an em dash, a subscript and a ≥ in
    # them: pydicom then replaces every character it cannot encode with
    # a question mark, and the reader of the SR sees a sentence with
    # holes in it.  UTF-8 (ISO_IR 192) carries them all.
    dataset.SpecificCharacterSet = "ISO_IR 192"

    # The SOP Common module: the UIDs have to be in the dataset as well,
    # not only in the file meta.
    dataset.SOPClassUID = COMPREHENSIVE_SR_SOP_CLASS_UID
    dataset.SOPInstanceUID = sop_instance_uid

    # -- patient ----------------------------------------------------------
    patient_name = str(patient.get("name") or patient.get("patient_id") or "Anonymous")
    dataset.PatientName = patient_name.replace("^", " ").title()
    dataset.PatientID = str(patient.get("patient_id") or "unknown")
    birth_date = patient.get("birth_date") or patient.get("dob")
    if birth_date:
        dataset.PatientBirthDate = str(birth_date)
    sex = str(patient.get("sex") or "").upper()
    if sex in ("M", "F", "O", "OTHER", "UNKNOWN"):
        dataset.PatientSex = sex[0] if sex != "OTHER" else "O"

    # -- study ------------------------------------------------------------
    dataset.StudyInstanceUID = study_instance_uid
    dataset.StudyDate = study_date
    dataset.StudyTime = study_time
    dataset.StudyID = "1"
    dataset.AccessionNumber = ""
    dataset.ReferringPhysicianName = ""
    dataset.StudyDescription = "Stethos respiratory analysis"

    # -- series -----------------------------------------------------------
    dataset.SeriesInstanceUID = series_instance_uid
    dataset.SeriesNumber = 1
    dataset.Modality = "SR"
    dataset.SeriesDescription = "Stethos measurement report"
    dataset.InstanceNumber = 1

    # -- SR document general ---------------------------------------------
    dataset.ContentDate = study_date
    dataset.ContentTime = study_time
    dataset.CompletionFlag = "COMPLETE"
    dataset.VerificationFlag = "UNVERIFIED"

    # -- SR document content ---------------------------------------------
    content_children: List[Any] = []
    for modality in MODALITY_ORDER:
        result = modality_results.get(modality)
        if not isinstance(result, dict) or not result.get("success"):
            continue
        r = result.get("results", {}) or {}
        measurements = _measurements_for(modality, r)
        if not measurements:
            continue
        title = MODALITY_TITLES.get(modality, modality)
        content_children.append(
            _container(
                modality,
                STETHOS_CODING_SCHEME,
                title,
                measurements,
            )
        )

    if not content_children:
        content_children.append(_text_item("No analysis was completed for this session."))

    dataset.ValueType = "CONTAINER"
    dataset.ContinuityOfContent = "SEPARATE"
    dataset.ConceptNameCodeSequence = [
        _code(*CONCEPT_IMAGING_MEASUREMENT_REPORT)
    ]
    dataset.ContentSequence = content_children

    # -- save -------------------------------------------------------------
    # The transfer syntax in the file meta decides the encoding, so the
    # deprecated is_little_endian / is_implicit_VR flags are not set.
    pydicom.dcmwrite(
        output_path,
        dataset,
        enforce_file_format=True,
    )
    return output_path
