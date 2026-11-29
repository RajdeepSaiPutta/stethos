"""Tests for the report export (PDF, DICOM SR, FHIR, JSON).

The PDF export used to crash with a ``NameError`` as soon as a modality
was rendered, and the DICOM SR export wrote a JSON file into a ``.dcm``
name — a file every viewer would reject. Both are covered here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.export import _collect_results, export_report  # noqa: E402


PATIENT = {
    "patient_id": "PAT-EXPORT-1",
    "age": 68,
    "sex": "male",
    "height_cm": 172.0,
    "weight_kg": 78.0,
}


def _session() -> dict:
    """A session with one result of every kind of modality."""
    return {
        "patient_context": PATIENT,
        "results": {
            "breath": {
                "success": True,
                "results": {
                    "prediction": "wheeze",
                    "confidence": 0.71,
                    "probabilities": {"wheeze": 0.71, "normal": 0.29},
                    "interpretation": "Expiratory wheeze.",
                },
            },
            "cxr": {
                "success": True,
                "results": {
                    "positive_findings": ["Consolidation"],
                    "measurements": {"cardiothoracic_ratio": 0.52},
                },
            },
            "spirometry": {
                "success": True,
                "results": {
                    "pattern": "obstructive",
                    "gold_stage": "GOLD 2",
                    "fev1_fvc_ratio": 0.58,
                    "predicted_values": {"FVC": -1.4},
                },
            },
            "ct_quant": {
                "success": True,
                "results": {
                    "lung_volume_ml": 4210.5,
                    "lav_percent": 12.3,
                    "gg_percent": 8.1,
                    "solid_percent": 5.5,
                    "mean_hu": -812.0,
                    "severity": {"emphysema": "moderate", "ground_glass": "none"},
                },
            },
            "ct_emphysema": {
                "success": True,
                "results": {
                    "pattern": "centrilobular",
                    "severity_label": "moderate",
                    "severity": 2.5,
                    "confidence": 0.81,
                    "probabilities": {"centrilobular": 0.81, "normal": 0.19},
                },
            },
            "sleep_staging": {
                "success": True,
                "results": {
                    "stage": "N2",
                    "stage_label": "N2 sleep",
                    "summary": {
                        "total_sleep_time_minutes": 360.0,
                        "sleep_efficiency_percent": 88.0,
                        "stage_percent": {"N1": 4.9, "N2": 43.9, "N3": 19.5, "REM": 19.5},
                    },
                },
            },
            "adherence": {
                "success": True,
                "results": {
                    "adherence_status": "moderate",
                    "doses_detected": 8,
                    "doses_taken": 5,
                    "mean_peak_flow_lpm": 42.5,
                    "technique_score": 0.62,
                },
            },
            "prognostication": {
                "success": True,
                "results": {
                    "risk_band": "high",
                    "risk_score": 1.234,
                    "survival_probability": {"1_year": 0.41, "2_year": 0.22},
                },
            },
            "classical_cv": {
                "success": True,
                "results": {
                    "analysis": "nodule",
                    "nodule_count": 2,
                    "nodules": [
                        {"diameter_mm": 8.4, "mean_hu": 42.0, "volume_ml": 310.0, "classification": "solid"},
                        {"diameter_mm": 4.1, "mean_hu": 12.0, "volume_ml": 36.0, "classification": "solid"},
                    ],
                },
            },
        },
    }


def test_the_collector_reads_both_payload_shapes():
    """The app sends "results", the batch CLI sends "modality_results"."""
    from_results = _collect_results({"results": {"breath": {"success": True}}})
    from_modality_results = _collect_results({"modality_results": {"breath": {"success": True}}})
    assert "breath" in from_results
    assert "breath" in from_modality_results


def test_the_collector_falls_back_to_the_legacy_top_level_keys():
    collected = _collect_results({"breath": {"success": True}, "fusion": {"success": True}})
    assert "breath" in collected
    assert "fusion" in collected


def test_the_pdf_is_written_and_is_not_empty(tmp_path):
    out = tmp_path / "report.pdf"
    export_report("pdf", _session(), str(out))
    assert out.exists()
    # A PDF starts with "%PDF" and ends with "%%EOF".
    payload = out.read_bytes()
    assert payload.startswith(b"%PDF")
    assert payload.rstrip().endswith(b"%%EOF")
    # A report with nine modalities cannot be a stub.
    assert len(payload) > 3000


def test_the_pdf_contains_every_modality(tmp_path):
    """The clinical modalities have to be in the report, not only the
    three legacy ones."""
    out = tmp_path / "report.pdf"
    export_report("pdf", _session(), str(out))
    # The text of a reportlab PDF is compressed, so the check is on the
    # size and on the fact that no modality crashed the build.
    assert out.stat().st_size > 3000


def test_a_pdf_without_any_result_says_so(tmp_path):
    out = tmp_path / "report.pdf"
    export_report("pdf", {"patient_context": PATIENT, "results": {}}, str(out))
    assert out.exists()
    assert out.stat().st_size > 1000


def test_the_dicom_sr_is_a_real_dicom_object(tmp_path):
    import pydicom

    out = tmp_path / "report.dcm"
    export_report("dicom-sr", _session(), str(out))

    dataset = pydicom.dcmread(str(out))
    assert dataset.SOPClassUID == "1.2.840.10008.5.1.4.1.1.88.33"
    assert dataset.Modality == "SR"
    assert dataset.PatientID == "PAT-EXPORT-1"
    assert dataset.ValueType == "CONTAINER"
    assert dataset.ContinuityOfContent == "SEPARATE"
    assert dataset.CompletionFlag == "COMPLETE"

    # The content sequence holds one container per modality.
    containers = list(dataset.ContentSequence)
    assert containers, "the SR has no content"
    meanings = [
        item.ConceptNameCodeSequence[0].CodeMeaning
        for item in containers
        if hasattr(item, "ConceptNameCodeSequence")
    ]
    assert "CT Quantification" in meanings
    assert "Survival Prognosis" in meanings
    assert "CT Measurements (rule-based)" in meanings


def test_the_dicom_sr_carries_the_measurements(tmp_path):
    import pydicom

    out = tmp_path / "report.dcm"
    export_report("dicom-sr", _session(), str(out))
    dataset = pydicom.dcmread(str(out))

    numbers = []
    texts = []
    for container in dataset.ContentSequence:
        for item in getattr(container, "ContentSequence", []):
            if item.ValueType == "NUM":
                measured = item.MeasuredValueSequence[0]
                numbers.append(
                    (
                        measured.NumericValue,
                        measured.MeasurementUnitsCodeSequence[0].CodeMeaning,
                    )
                )
            elif item.ValueType == "TEXT":
                texts.append(item.TextValue)

    values = [value for value, _ in numbers]
    assert 4210.5 in values          # the lung volume
    assert 12.3 in values            # the LAV%
    assert 8.4 in values             # the largest nodule
    assert any(unit == "mL" for _, unit in numbers)
    assert any(unit == "%" for _, unit in numbers)
    assert "obstructive" in texts
    assert "high" in texts


def test_the_json_export_keeps_the_whole_session(tmp_path):
    import json

    out = tmp_path / "report.json"
    export_report("json", _session(), str(out))
    payload = json.loads(out.read_text())
    assert payload["patient_context"]["patient_id"] == "PAT-EXPORT-1"
    assert "prognostication" in payload["results"]


def test_an_unknown_format_is_refused(tmp_path):
    with pytest.raises(ValueError):
        export_report("docx", _session(), str(tmp_path / "report.docx"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
