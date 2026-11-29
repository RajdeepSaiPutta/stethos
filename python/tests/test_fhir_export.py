"""Tests for the FHIR R4 export.

The export has to produce valid FHIR for every modality the sidecar can
run, including the CT and sleep models that were added later.
"""

from __future__ import annotations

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
        }


def test_failed_inference_produces_no_resources():
    output = export_fhir_from_stethos(
        "PAT-5", {"ct_quant": {"success": False, "error": "no lung"}}
    )
    assert output["bundle"]["entry"] == []
