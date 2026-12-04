"""Tests for the FHIR R4 export.

The export has to produce valid FHIR for every modality the sidecar can
run, including the CT and sleep models that were added later.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.fhir_export import (  # noqa: E402
    LOCAL_CODES,
    LOCAL_CODE_SYSTEM,
    LOINC_CODES,
    FHIRBundleBuilder,
    export_fhir_from_stethos,
)


def _observations(bundle):
    return [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "Observation"
    ]


def _codes(observation):
    return {coding["code"] for coding in observation["code"]["coding"]}


def test_ct_quant_becomes_observations():
    result = {
        "success": True,
        "results": {
            "lung_volume_ml": 4210.5,
            "lav_percent": 12.3,
            "gg_percent": 8.1,
            "solid_percent": 5.5,
            "mean_hu": -812.0,
            "severity": {"emphysema": "moderate", "ground_glass": "none"},
        },
        "metadata": {"model": "ct_quant_v1"},
    }
    output = export_fhir_from_stethos("PAT-1", {"ct_quant": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOCAL_CODES.LAV_PERCENT in codes
    assert LOCAL_CODES.GG_PERCENT in codes
    assert LOCAL_CODES.LUNG_VOLUME_ML in codes
    assert LOCAL_CODES.MEAN_LUNG_HU in codes

    lav = next(o for o in observations if LOCAL_CODES.LAV_PERCENT in _codes(o))
    assert lav["valueQuantity"]["value"] == pytest.approx(12.3)
    assert lav["valueQuantity"]["unit"] == "%"

    # Every observation has to reference the patient and the encounter.
    for observation in observations:
        assert observation["subject"]["reference"] == "Patient/PAT-1"
        assert observation["encounter"]["reference"].startswith("Encounter/")
        assert observation["status"] == "final"


def test_a_partial_scan_has_no_lung_volume_observation():
    """The lung volume is absent when the scan cuts the lung.

    An observation of a lung volume that was never measured is a
    measurement of nothing, and the bundle must not carry one.
    """
    result = {
        "success": True,
        "results": {
            "lung_volume_ml": None,
            "lung_volume_complete": False,
            "lung_cut_off_by_scan_edge": True,
            "lav_percent": 5.43,
            "gg_percent": 12.7,
            "mean_hu": -805.0,
        },
    }
    output = export_fhir_from_stethos("PAT-PARTIAL", {"ct_quant": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    # The fractions are ratios inside the lung that is there.
    assert LOCAL_CODES.LAV_PERCENT in codes
    assert LOCAL_CODES.GG_PERCENT in codes
    # The lung volume is not one of them.
    assert LOCAL_CODES.LUNG_VOLUME_ML not in codes

    text = json.dumps(output["bundle"])
    assert "cuts the lung" in text


def test_sleep_staging_uses_the_loinc_duration_codes():
    result = {
        "success": True,
        "results": {
            "summary": {
                "total_sleep_time_minutes": 360.0,
                "sleep_efficiency_percent": 88.0,
                "stage_minutes": {"W": 50.0, "N1": 20.0, "N2": 180.0, "N3": 80.0, "REM": 80.0},
                "stage_percent": {"W": 12.2, "N1": 4.9, "N2": 43.9, "N3": 19.5, "REM": 19.5},
            }
        },
    }
    output = export_fhir_from_stethos("PAT-2", {"sleep_staging": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOINC_CODES.SLEEP_DURATION in codes
    assert LOINC_CODES.DEEP_SLEEP_DURATION in codes
    assert LOINC_CODES.REM_SLEEP_DURATION in codes
    assert LOCAL_CODES.SLEEP_EFFICIENCY in codes

    duration = next(o for o in observations if LOINC_CODES.SLEEP_DURATION in _codes(o))
    assert duration["valueQuantity"]["value"] == pytest.approx(6.0)


def test_ct_emphysema_becomes_observations():
    result = {
        "success": True,
        "results": {
            "pattern": "centrilobular",
            "severity": 2.5,
            "severity_label": "moderate",
            "confidence": 0.81,
        },
        "metadata": {"model": "ct_emphysema_v1"},
    }
    output = export_fhir_from_stethos("PAT-3", {"ct_emphysema": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOCAL_CODES.EMPHYSEMA_PATTERN in codes
    assert LOCAL_CODES.EMPHYSEMA_SEVERITY in codes


def test_the_local_code_system_is_declared():
    """A local code has to say which system it belongs to."""
    assert LOCAL_CODE_SYSTEM.startswith("http")
    assert "/" in LOCAL_CODE_SYSTEM


def test_adherence_becomes_observations():
    result = {
        "success": True,
        "results": {
            "adherence_status": "moderate",
            "doses_detected": 8,
            "doses_taken": 5,
            "mean_peak_flow_lpm": 42.5,
        },
    }
    output = export_fhir_from_stethos("PAT-6", {"adherence": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOCAL_CODES.ADHERENCE_DOSES_DETECTED in codes
    assert LOCAL_CODES.ADHERENCE_DOSES_TAKEN in codes
    assert LOCAL_CODES.ADHERENCE_PEAK_FLOW in codes

    taken = next(o for o in observations if LOCAL_CODES.ADHERENCE_DOSES_TAKEN in _codes(o))
    assert taken["valueQuantity"]["value"] == pytest.approx(5.0)


def test_prognostication_becomes_observations():
    result = {
        "success": True,
        "results": {
            "risk_band": "high",
            "risk_score": 1.234,
            "survival_probability": {"1_year": 0.41, "2_year": 0.22, "5_year": 0.08},
        },
    }
    output = export_fhir_from_stethos("PAT-7", {"prognostication": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOCAL_CODES.PROGNOSTICATION_RISK_SCORE in codes
    assert LOCAL_CODES.PROGNOSTICATION_SURVIVAL in codes

    score = next(o for o in observations if LOCAL_CODES.PROGNOSTICATION_RISK_SCORE in _codes(o))
    assert score["valueQuantity"]["value"] == pytest.approx(1.234)

    # Three horizons -> three survival observations.
    survival = [o for o in observations if LOCAL_CODES.PROGNOSTICATION_SURVIVAL in _codes(o)]
    assert len(survival) == 3
    values = sorted(o["valueQuantity"]["value"] for o in survival)
    assert values == pytest.approx([8.0, 22.0, 41.0])


def test_the_classical_cv_measurements_become_observations():
    result = {
        "success": True,
        "results": {
            "analysis": "nodule",
            "nodule_count": 2,
            "nodules": [
                {"diameter_mm": 8.4, "mean_hu": 42.0, "volume_ml": 310.0},
                {"diameter_mm": 4.1, "mean_hu": 12.0, "volume_ml": 36.0},
            ],
        },
    }
    output = export_fhir_from_stethos("PAT-8", {"classical_cv": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOCAL_CODES.CLASSICAL_NODULE_COUNT in codes
    assert LOCAL_CODES.CLASSICAL_NODULE_DIAMETER in codes

    count = next(o for o in observations if LOCAL_CODES.CLASSICAL_NODULE_COUNT in _codes(o))
    assert count["valueQuantity"]["value"] == pytest.approx(2.0)

    # One observation per nodule, and the diameters are kept.
    diameters = sorted(
        o["valueQuantity"]["value"]
        for o in observations
        if LOCAL_CODES.CLASSICAL_NODULE_DIAMETER in _codes(o)
    )
    assert diameters == pytest.approx([4.1, 8.4])


def test_the_airway_measurement_becomes_observations():
    result = {
        "success": True,
        "results": {
            "analysis": "airway",
            "pi10": 4.3,
            "wall_thickness_mm": 1.2,
            "bronchiectasis_criterion_met": True,
        },
    }
    output = export_fhir_from_stethos("PAT-9", {"classical_cv": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOCAL_CODES.CLASSICAL_PI10 in codes
    assert LOCAL_CODES.CLASSICAL_AIRWAY_WALL in codes


def test_the_rv_lv_ratio_becomes_an_observation():
    result = {
        "success": True,
        "results": {
            "analysis": "embolism",
            "rv_lv_ratio": 1.24,
            "rv_overloaded": True,
            "threshold": 1.0,
        },
    }
    output = export_fhir_from_stethos("PAT-10", {"classical_cv": result})
    observations = _observations(output["bundle"])
    ratio = next(
        o for o in observations if LOCAL_CODES.CLASSICAL_RV_LV_RATIO in _codes(o)
    )
    assert ratio["valueQuantity"]["value"] == pytest.approx(1.24)


def test_a_failed_classical_cv_analysis_produces_no_observation():
    """The RV/LV ratio of a non-contrast CT is null - it must not be written
    as a zero."""
    result = {
        "success": True,
        "results": {
            "analysis": "embolism",
            "rv_lv_ratio": None,
            "reason": "no contrast-enhanced blood pool found",
        },
    }
    output = export_fhir_from_stethos("PAT-11", {"classical_cv": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)
    assert LOCAL_CODES.CLASSICAL_RV_LV_RATIO not in codes


def test_the_bundle_is_a_valid_fhir_bundle():
    output = export_fhir_from_stethos(
        "PAT-4",
        {
            "spirometry": {
                "success": True,
                "results": {"predicted_values": {"FVC": 3.2}, "pattern": "Normal"},
            }
        },
    )
    bundle = output["bundle"]
    assert bundle["resourceType"] == "Bundle"
    assert bundle["type"] == "collection"
    for entry in bundle["entry"]:
        resource = entry["resource"]
        assert entry["fullUrl"].startswith("urn:uuid:")
        assert resource["id"]
        assert resource["resourceType"] in {
            "DiagnosticReport",
            "Observation",
            "ServiceRequest",
            "Patient",
            "Encounter",
        }


# ---------------------------------------------------------------------------
# the patient and the encounter
# ---------------------------------------------------------------------------


def _resources(bundle: dict, resource_type: str) -> list:
    return [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == resource_type
    ]


def test_the_bundle_carries_the_patient_the_reports_point_at():
    output = export_fhir_from_stethos(
        "PAT-40",
        {
            "spirometry": {
                "success": True,
                "results": {"measured_values": {"FVC": 3.2}, "pattern": "Normal"},
            }
        },
        patient_context={"patient_id": "PAT-40", "age": 68, "sex": "male"},
    )
    bundle = output["bundle"]

    patients = _resources(bundle, "Patient")
    assert len(patients) == 1
    assert patients[0]["id"] == "PAT-40"
    assert patients[0]["gender"] == "male"

    # The report points at the patient, and the patient is there.
    reports = _resources(bundle, "DiagnosticReport")
    assert reports
    for report in reports:
        assert report["subject"]["reference"] == "Patient/PAT-40"


def test_the_bundle_carries_the_encounter_the_reports_point_at():
    output = export_fhir_from_stethos(
        "PAT-41",
        {
            "spirometry": {
                "success": True,
                "results": {"measured_values": {"FVC": 3.2}, "pattern": "Normal"},
            }
        },
    )
    bundle = output["bundle"]

    encounters = _resources(bundle, "Encounter")
    assert len(encounters) == 1
    encounter = encounters[0]
    assert encounter["status"] == "finished"
    assert encounter["class"]["code"] == "AMB"
    assert encounter["subject"]["reference"] == "Patient/PAT-41"

    # Every reference to the encounter resolves.
    for report in _resources(bundle, "DiagnosticReport"):
        assert report["encounter"]["reference"] == f"Encounter/{encounter['id']}"
    for observation in _resources(bundle, "Observation"):
        assert observation["encounter"]["reference"] == f"Encounter/{encounter['id']}"


def test_the_body_measurements_are_observations_and_not_fields_of_the_patient():
    output = export_fhir_from_stethos(
        "PAT-42",
        {
            "spirometry": {
                "success": True,
                "results": {"measured_values": {"FVC": 3.2}, "pattern": "Normal"},
            }
        },
        patient_context={
            "patient_id": "PAT-42",
            "age": 68,
            "sex": "female",
            "height_cm": 172.0,
            "weight_kg": 78.0,
            "bmi": 26.4,
        },
    )
    bundle = output["bundle"]

    patient = _resources(bundle, "Patient")[0]
    # The date of birth is not invented from the age.
    assert "birthDate" not in patient
    assert "name" not in patient

    codes = set()
    for observation in _resources(bundle, "Observation"):
        codes |= _codes(observation)
    assert "8302-2" in codes   # body height
    assert "29463-7" in codes  # body weight
    assert "39156-5" in codes  # body mass index


def test_a_sex_that_is_not_a_gender_is_left_out():
    output = export_fhir_from_stethos(
        "PAT-43",
        {"spirometry": {"success": True, "results": {"pattern": "Normal"}}},
        patient_context={"patient_id": "PAT-43", "sex": "not recorded"},
    )
    patient = _resources(output["bundle"], "Patient")[0]
    assert "gender" not in patient


def test_the_bundle_carries_a_patient_even_without_any_demographics():
    output = export_fhir_from_stethos(
        "PAT-44",
        {"spirometry": {"success": True, "results": {"pattern": "Normal"}}},
    )
    patients = _resources(output["bundle"], "Patient")
    assert len(patients) == 1
    assert patients[0]["id"] == "PAT-44"
    assert "gender" not in patients[0]


# ---------------------------------------------------------------------------
# the spirometry measurements
# ---------------------------------------------------------------------------


def _spirometry_result() -> dict:
    """The result of a live session: measured values and an estimate."""
    return {
        "success": True,
        "results": {
            "pattern": "Obstructive",
            "gold_stage": "GOLD 2 (Moderate)",
            "fev1_fvc_ratio": 0.67,
            "measured_values": {
                "FVC": 6.64,
                "FEV1": 4.45,
                "FEV1_FVC": 0.67,
                "PEF": 7.2,
            },
            "predicted_values": {"FVC": -1.4, "FEV1": 3.1},
            "clinical_note": (
                "The pattern comes from a model trained on synthetic traces."
            ),
        },
    }


def test_the_bundle_carries_the_measured_spirometry_values():
    """The Observations carry what the spirometer measured."""
    output = export_fhir_from_stethos("PAT-12", {"spirometry": _spirometry_result()})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)

    assert LOINC_CODES.FVC in codes
    assert LOINC_CODES.FEV1 in codes
    assert LOINC_CODES.FEV1_FVC in codes
    assert LOINC_CODES.PEF in codes

    fvc = next(o for o in observations if LOINC_CODES.FVC in _codes(o))
    assert fvc["valueQuantity"]["value"] == pytest.approx(6.64)
    assert fvc["valueQuantity"]["unit"] == "L"

    # The ratio is measured as a fraction and written in per cent.
    ratio = next(o for o in observations if LOINC_CODES.FEV1_FVC in _codes(o))
    assert ratio["valueQuantity"]["value"] == pytest.approx(67.0)


def test_the_estimate_of_the_model_is_not_written_as_a_measurement():
    """A model output is not a vital sign of the patient.

    The Observations used to be built from ``predicted_values`` - the
    output of a regression head that was trained on synthetic pulmonary
    function traces.  An Observation with a LOINC code for FVC states
    the value as a measurement of this patient, and that is a clinical
    error that no type checker sees.
    """
    output = export_fhir_from_stethos("PAT-13", {"spirometry": _spirometry_result()})
    observations = _observations(output["bundle"])

    values = []
    for observation in observations:
        quantity = observation.get("valueQuantity")
        if quantity:
            values.append(float(quantity["value"]))
    # The estimate of the model (-1.4 L) is nowhere in the bundle.
    assert not any(abs(value + 1.4) < 1e-6 for value in values)
    assert not any(abs(value - 3.1) < 1e-6 for value in values)


def test_a_parameter_that_was_not_measured_is_not_an_observation():
    """A parameter that was not measured is missing, not zero."""
    result = _spirometry_result()
    result["results"]["measured_values"] = {"FVC": 6.64, "FEV1": 4.45}
    output = export_fhir_from_stethos("PAT-14", {"spirometry": result})
    observations = _observations(output["bundle"])
    codes = set()
    for observation in observations:
        codes |= _codes(observation)
    assert LOINC_CODES.FVC in codes
    assert LOINC_CODES.FEV1_FVC not in codes
    assert LOINC_CODES.PEF not in codes


def test_the_pattern_carries_the_note_that_it_is_the_model_speaking():
    output = export_fhir_from_stethos("PAT-15", {"spirometry": _spirometry_result()})
    observations = _observations(output["bundle"])
    pattern = next(
        o
        for o in observations
        if "Obstructive" in json.dumps(o.get("code", {}))
    )
    notes = " ".join(note.get("text", "") for note in pattern.get("note", []))
    assert "synthetic" in notes


def test_failed_inference_produces_no_resources():
    output = export_fhir_from_stethos(
        "PAT-5", {"ct_quant": {"success": False, "error": "no lung"}}
    )
    assert output["bundle"]["entry"] == []


def test_a_value_that_was_not_measured_is_not_a_zero():
    """The conclusion of a modality says *not measured*, never a zero.

    A bundle is read by another system, and "0 nodules" or "N/A ml" in
    the conclusion of a report is a statement about a patient that no
    measurement supports.  The text of the conclusion has to carry the
    absence in words.
    """
    builder = FHIRBundleBuilder("PAT-ABSENT")

    # A chest X-ray whose findings were never counted.
    cxr = builder._build_conclusion_text(
        "cxr", {"results": {"positive_findings": None, "measurements": {}}}
    )
    assert "not measured" in cxr, cxr
    assert "No significant findings" not in cxr, cxr

    # A quantitative CT whose fractions were never computed.
    ct = builder._build_conclusion_text("ct_quant", {"results": {}})
    assert "not measured" in ct, ct
    assert "N/A" not in ct, ct

    # An inhaler session that was never calibrated.
    adherence = builder._build_conclusion_text(
        "adherence",
        {"results": {"doses_detected": 3, "doses_taken": 2, "adherence_status": "good"}},
    )
    assert "not calibrated" in adherence, adherence
    assert "N/A" not in adherence, adherence

    # A sleep study with no summary.
    sleep = builder._build_conclusion_text("sleep_staging", {"results": {}})
    assert "not measured" in sleep, sleep
    assert "N/A" not in sleep, sleep


def test_the_conclusion_codes_are_codeable_concepts():
    """``conclusionCode`` is a list of CodeableConcept, not of Coding.

    A bare Coding is not valid FHIR: the official HAPI validator parses it
    as an unknown element and reports "Unknown element 'system' found while
    parsing". The validator is the gate of W2-06, and this is the defect
    it found.
    """
    result = {
        "success": True,
        "results": {
            "lung_volume_ml": 4210.5,
            "lav_percent": 12.3,
            "gg_percent": 8.1,
            "solid_percent": 5.5,
            "mean_hu": -812.0,
            "severity": {"emphysema": "moderate", "ground_glass": "none"},
        },
        "metadata": {"model": "ct_quant_v2"},
    }
    output = export_fhir_from_stethos("PAT-20", {"ct_quant": result})
    reports = [
        entry["resource"]
        for entry in output["bundle"]["entry"]
        if entry["resource"]["resourceType"] == "DiagnosticReport"
    ]
    assert reports, "the CT report is missing from the bundle"

    conclusion_codes = reports[0].get("conclusionCode", [])
    assert conclusion_codes, "the emphysema conclusion did not reach the bundle"
    for concept in conclusion_codes:
        assert set(concept.keys()) == {"coding"}, concept
        coding = concept["coding"][0]
        assert coding["system"]
        assert coding["code"]


def _instants(resource: dict):
    """Every FHIR instant a resource carries."""
    for key in ("effectiveDateTime", "issued", "created", "lastUpdated"):
        value = resource.get(key)
        if isinstance(value, str):
            yield key, value
    period = resource.get("period")
    if isinstance(period, dict) and isinstance(period.get("start"), str):
        yield "period.start", period["start"]
    meta = resource.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("lastUpdated"), str):
        yield "meta.lastUpdated", meta["lastUpdated"]


def test_every_instant_is_utc_with_one_timezone_marker():
    """FHIR wants `...Z`, not the `...+00:00Z` of isoformat plus a suffix.

    The official validator rejects the doubled zone with HAPI-1830, and
    every DiagnosticReport, Observation, Encounter and CarePlan carries
    the defect, so the whole bundle fails to parse.
    """
    import re

    output = export_fhir_from_stethos(
        "PAT-5",
        {
            "spirometry": {
                "success": True,
                "results": {"predicted_values": {"FVC": 3.2}, "pattern": "Normal"},
            }
        },
        care_plan={"intent": "Review in the clinic in three months."},
    )
    bundle = output["bundle"]
    stamps = list(_instants(bundle))
    for entry in bundle["entry"]:
        stamps.extend(_instants(entry["resource"]))

    assert stamps
    pattern = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    for key, stamp in stamps:
        assert pattern.match(stamp), f"{key} is not a FHIR instant: {stamp}"
