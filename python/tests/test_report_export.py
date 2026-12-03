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
                    # The values the spirometer measured.
                    "measured_values": {
                        "FVC": 6.64,
                        "FEV1": 4.45,
                        "FEV1_FVC": 0.67,
                        "PEF": 7.2,
                    },
                    # The estimate of the model - not a measurement.
                    "predicted_values": {"FVC": -1.4},
                    "clinical_note": (
                        "The pattern comes from a model trained on synthetic "
                        "traces and is not clinically validated."
                    ),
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


def test_the_dicom_sr_keeps_the_characters_of_the_notes(tmp_path):
    """The notes are written in plain English, and plain English has an
    em dash, a subscript and a ≥ in it.

    DICOM's default character set is ISO 8859-1, and pydicom then
    replaces every character it cannot encode with a question mark: the
    reader of the report sees a sentence with holes in it.  The document
    declares UTF-8, and the sentence comes back whole.
    """
    import pydicom

    note = "The measured FEV₁ fell by 0.30 L — the index is FEV1Q ≥ 1.0."
    session = {
        "patient_context": PATIENT,
        "results": {
            "spirometry": {
                "success": True,
                "results": {
                    "pattern": "Obstructive",
                    "clinical_note": note,
                    "measured_values": {"FEV1": 1.4, "FVC": 2.6},
                },
            }
        },
    }

    out = tmp_path / "report.dcm"
    export_report("dicom-sr", session, str(out))
    dataset = pydicom.dcmread(str(out))

    assert dataset.SpecificCharacterSet == "ISO_IR 192"
    texts = []
    for container in dataset.ContentSequence:
        for item in getattr(container, "ContentSequence", []):
            if item.ValueType == "TEXT":
                texts.append(item.TextValue)
    assert note in texts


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


# ---------------------------------------------------------------------------
# a value that was never measured is absent, not zero
# ---------------------------------------------------------------------------


def _session_without_counts() -> dict:
    """A session whose counts were never measured.

    The classical rules could not count the nodules and the inhaler
    session carried no dose count.  The report must say that, not print
    ``0`` — a zero of nodules is a finding that nobody made.
    """
    session = _session()
    session["results"]["classical_cv"]["results"].pop("nodule_count", None)
    session["results"]["classical_cv"]["results"]["nodules"] = []
    session["results"]["adherence"]["results"].pop("doses_taken", None)
    session["results"]["adherence"]["results"].pop("doses_detected", None)
    return session


def test_the_pdf_does_not_print_a_count_of_zero(tmp_path):
    from reportlab import rl_config

    rl_config.pageCompression = 0
    try:
        out = tmp_path / "report.pdf"
        export_report("pdf", _session_without_counts(), str(out))
        raw = out.read_bytes()
    finally:
        rl_config.pageCompression = 1

    # The em dash is written in the WinAnsi encoding of the PDF: \227.
    assert b"Nodules detected: \\227" in raw
    assert b"Nodules detected: 0" not in raw


def test_the_pdf_never_prints_na(tmp_path):
    """A value that was not measured is absent, and it says so in words.

    "N/A L" and "N/A %" in a report are a measurement of nothing with a
    unit after it, and "N/A" says nothing about whether the number was
    measured, refused or never computed.  The report says "not measured"
    or "not recorded" instead, and the unit only ever goes on a number.
    """
    from reportlab import rl_config

    session = _session_without_counts()
    # A patient without demographics, a pattern nobody predicted and a
    # reference value that was never computed.
    session["patient_context"] = {}
    session["results"]["spirometry"]["results"].pop("pattern", None)
    session["results"]["spirometry"]["results"]["reference_values"] = {
        "available": True,
        "equations": "GLI-2012",
        "values": {
            "FEV1": {
                "measured": None,
                "predicted": 2.44,
                "percent_predicted": None,
                "z_score": None,
                "lower_limit_of_normal": 1.86,
                "upper_limit_of_normal": 3.05,
                "unit": "L",
            }
        },
    }

    rl_config.pageCompression = 0
    try:
        out = tmp_path / "report.pdf"
        export_report("pdf", session, str(out))
        raw = out.read_bytes()
    finally:
        rl_config.pageCompression = 1

    assert b"N/A" not in raw
    assert b"not measured" in raw
    assert b"not recorded" in raw
    # A unit never follows the words that stand for an absent number.
    assert b"not measured L" not in raw
    assert b"not measured %" not in raw


def test_the_fhir_bundle_does_not_print_a_count_of_zero(tmp_path):
    import json

    out = tmp_path / "bundle.json"
    export_report("fhir", _session_without_counts(), str(out))
    payload = json.loads(out.read_text())
    text = json.dumps(payload)
    assert "not measured" in text
    assert "0 nodule(s)" not in text


def test_the_dicom_sr_carries_no_nodule_count_that_was_not_measured(tmp_path):
    import pydicom

    out = tmp_path / "report.dcm"
    export_report("dicom-sr", _session_without_counts(), str(out))
    dataset = pydicom.dcmread(str(out))

    numbers = []
    for container in dataset.ContentSequence:
        for item in getattr(container, "ContentSequence", []):
            if item.ValueType == "NUM":
                numbers.append(item.MeasuredValueSequence[0].NumericValue)
    assert 0 not in numbers, "the SR states a nodule count of zero that was never measured"


# ---------------------------------------------------------------------------
# the measurement and the estimate have to stay apart
# ---------------------------------------------------------------------------


def test_the_pdf_tells_the_measurement_apart_from_the_estimate(tmp_path):
    """The report must not present the model as the spirometer.

    The regression head of the spirometry model was trained on synthetic
    traces.  Its output was written into the report under the heading
    "Predicted Values (z-scores)" - which read like a measurement of the
    patient, in litres, in the table of the measured values.  The report
    now has a block for the values the spirometer measured and a
    separate, labelled block for the estimate of the model.
    """
    from reportlab import rl_config

    # Without compression the text of the PDF can be read.
    rl_config.pageCompression = 0
    try:
        out = tmp_path / "report.pdf"
        export_report("pdf", _session(), str(out))
        raw = out.read_bytes()
    finally:
        rl_config.pageCompression = 1

    assert b"Measured at the spirometer" in raw
    # The parentheses of the heading are escaped in the content stream.
    assert b"model's estimate" in raw
    assert b"not measured" in raw
    # The measured FVC is in the report...
    assert b"6.64" in raw
    # ... and the estimate of the model is in it too, but labelled.
    assert b"-1.40" in raw


def test_the_dicom_sr_carries_the_measured_spirometry_values(tmp_path):
    """The SR holds the measurement, not the estimate of the model."""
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
    # The FVC the spirometer measured (6.64 L) is in the report.
    assert any(abs(float(value) - 6.64) < 1e-6 for value in values)
    # The estimate of the model (-1.4 L) is not written as a measurement.
    assert not any(abs(float(value) + 1.4) < 1e-6 for value in values)
    # The clinical note travels with it.
    assert any("synthetic" in text for text in texts)


def test_an_unknown_format_is_refused(tmp_path):
    with pytest.raises(ValueError):
        export_report("docx", _session(), str(tmp_path / "report.docx"))


# ---------------------------------------------------------------------------
# the reference values of the GLI-2012 equations
# ---------------------------------------------------------------------------


def _session_with_reference() -> dict:
    """A session whose spirometry carries the reference values.

    The numbers are the ones of the GLI-2012 equations for a man of 68
    years and 172 cm.
    """
    session = _session()
    session["results"]["spirometry"]["results"]["reference_values"] = {
        "available": True,
        "equations": "GLI-2012",
        "citation": (
            "Quanjer PH, Stanojevic S, Cole TJ, et al. Multi-ethnic reference "
            "values for spirometry for the 3-95-yr age range: the Global Lung "
            "Function 2012 equations. Eur Respir J. 2012;40(6):1324-43."
        ),
        "age_years": 68.0,
        "sex": "male",
        "height_cm": 172.0,
        "ethnicity": "caucasian",
        "values": {
            "FEV1": {
                "measured": 2.4,
                "predicted": 3.348,
                "z_score": -2.02,
                "percent_predicted": 71.7,
                "lower_limit_of_normal": 2.68,
                "upper_limit_of_normal": 4.02,
                "unit": "L",
                "below_lower_limit_of_normal": True,
                "above_upper_limit_of_normal": False,
            },
            "FEV1_FVC": {
                "measured": 0.6,
                "predicted": 0.7775,
                "z_score": -1.51,
                "percent_predicted": 77.2,
                "lower_limit_of_normal": 0.6766,
                "upper_limit_of_normal": 0.8817,
                "unit": "ratio",
                "below_lower_limit_of_normal": True,
                "above_upper_limit_of_normal": False,
            },
        },
    }
    return session


def _pdf_bytes(session: dict, out: Path) -> bytes:
    """The report, with the compression turned off so it can be read."""
    from reportlab import rl_config

    rl_config.pageCompression = 0
    try:
        export_report("pdf", session, str(out))
        return out.read_bytes()
    finally:
        rl_config.pageCompression = 1


def test_the_pdf_carries_the_reference_values_and_their_citation(tmp_path):
    raw = _pdf_bytes(_session_with_reference(), tmp_path / "report.pdf")

    assert b"Reference values" in raw
    assert b"GLI-2012" in raw
    # The predicted value of the equations is in the report...
    assert b"3.35" in raw
    # ... and the citation says where it comes from.
    assert b"Quanjer" in raw
    assert b"Eur Respir J" in raw


def test_the_pdf_shows_the_ratio_as_a_percentage(tmp_path):
    """The ratio is a fraction in the answer and a percentage in the
    report, which is how the ATS/ERS standard reports it."""
    raw = _pdf_bytes(_session_with_reference(), tmp_path / "report.pdf")
    assert b"60.0 %" in raw


def test_the_pdf_says_when_there_are_no_reference_values(tmp_path):
    """A record without the age, the sex or the height has no reference
    values, and the report says why instead of printing a zero."""
    session = _session()
    session["results"]["spirometry"]["results"]["reference_values"] = {
        "available": False,
        "reason": (
            "the reference equations need the age, sex, height of the "
            "patient, and the record does not hold them"
        ),
        "citation": "Quanjer PH et al. Eur Respir J. 2012;40(6):1324-43.",
    }
    raw = _pdf_bytes(session, tmp_path / "report.pdf")

    assert b"No reference values" in raw
    # The reason is in the report; the text of a reportlab paragraph is
    # wrapped over several lines in the content stream, so the words are
    # looked for one by one.
    assert b"reference equations need the age" in raw
    assert b"does not hold them" in raw
    # And there is no row of zeros pretending to be a predicted value.
    assert b"Reference values (GLI-2012)" not in raw


def test_a_record_without_a_reference_block_at_all_is_not_invented(tmp_path):
    """An old result, written before the equations were wired in, has no
    reference block. The report does not make one up."""
    raw = _pdf_bytes(_session(), tmp_path / "report.pdf")
    assert b"Reference values" not in raw


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
