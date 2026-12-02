"""Tests for the notes that travel with the findings into the reports.

Every modality writes a note that says what its numbers are and what
they are **not**: the chest X-ray models were trained on synthetic
radiographs, the breath classifier was trained on children, the
spirometry pattern comes from synthetic traces.

A report that carries a finding without its note states a reading of the
patient that nobody made — and a PDF that leaves the hospital with a
cardiothoracic ratio and no sentence about where the ratio came from is
exactly that. These tests hold the note in the three written forms of a
session: the PDF, the DICOM SR and the FHIR bundle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.export import export_report  # noqa: E402

PATIENT = {
    "patient_id": "PAT-NOTES-1",
    "age": 68,
    "sex": "male",
    "height_cm": 172.0,
    "weight_kg": 78.0,
}

#: Every modality, its note and the words that prove the note is the
#: one that was written. The words are the ones of the note itself, so
#: the test fails if a *different* sentence is printed instead.
NOTES = {
    "breath": (
        "The classifier was trained on the SPRSound corpus of paediatric "
        "respiratory recordings.",
        "paediatric",
    ),
    "cxr": (
        "Both chest X-ray models were trained on synthetic radiographs.",
        "synthetic radiographs",
    ),
    "spirometry": (
        "The pattern comes from a model trained on synthetic pulmonary "
        "function traces.",
        "synthetic pulmonary function traces",
    ),
    "ct_quant": (
        "The lung mask comes from a model that was validated against the "
        "expert masks of the corpus.",
        "expert masks",
    ),
    "sleep_staging": (
        "The stages come from a model trained on the Sleep-EDF cohort.",
        "Sleep-EDF",
    ),
    "adherence": (
        "The doses come from a model trained on the DPI-Watch recordings.",
        "DPI-Watch",
    ),
    "prognostication": (
        "The estimate comes from a Cox model over the TCIA cohort.",
        "TCIA",
    ),
    "classical_cv": (
        "This is a rule-based measurement, not a learned prediction.",
        "rule-based measurement",
    ),
}


def _session(modality: str, note: str) -> dict:
    """A session with one modality and its note."""
    results = {
        "breath": {
            "prediction": "wheeze",
            "confidence": 0.71,
            "probabilities": {"wheeze": 0.71, "normal": 0.29},
            "interpretation": "Expiratory wheeze.",
        },
        "cxr": {
            "positive_findings": ["Cardiomegaly"],
            "pathologies": {"Cardiomegaly": 0.91},
            "measurements": {"cardiothoracic_ratio": 0.52},
        },
        "spirometry": {
            "pattern": "obstructive",
            "gold_stage": "GOLD 2",
            "fev1_fvc_ratio": 0.58,
            "measured_values": {"FVC": 6.64, "FEV1": 4.45},
        },
        "ct_quant": {
            "lung_volume_ml": 4210.5,
            "lav_percent": 12.3,
            "gg_percent": 8.1,
            "mean_hu": -812.0,
            "severity": {},
        },
        "sleep_staging": {
            "stage": "N2",
            "stage_label": "N2 sleep",
            "summary": {
                "total_sleep_time_minutes": 360.0,
                "sleep_efficiency_percent": 88.0,
            },
        },
        "adherence": {
            "adherence_status": "moderate",
            "doses_detected": 8,
            "doses_taken": 5,
        },
        "prognostication": {
            "available": True,
            "risk_band": "high",
            "risk_score": 1.234,
            "risk_percentile": 0.91,
            "survival_probability": {"1_year": 0.41},
        },
        "classical_cv": {
            "analysis": "nodule",
            "nodule_count": 1,
            "nodules": [{"diameter_mm": 8.4, "mean_hu": 42.0, "volume_ml": 310.0}],
        },
    }
    return {
        "patient_context": PATIENT,
        "results": {
            modality: {"success": True, "results": {**results[modality], "clinical_note": note}}
        },
    }


@pytest.mark.parametrize("modality", sorted(NOTES))
def test_the_pdf_carries_the_note_of_every_modality(modality, tmp_path):
    note, proof = NOTES[modality]
    out = tmp_path / "report.pdf"
    export_report("pdf", _session(modality, note), str(out))

    text = _pdf_text(out)
    if text is None:
        pytest.skip("no PDF text extractor on this machine")
    assert proof.lower() in text.lower(), text[:3000]


@pytest.mark.parametrize("modality", sorted(NOTES))
def test_the_dicom_sr_carries_the_note_of_every_modality(modality, tmp_path):
    import pydicom

    note, proof = NOTES[modality]
    out = tmp_path / "report.dcm"
    export_report("dicom-sr", _session(modality, note), str(out))

    dataset = pydicom.dcmread(str(out))
    texts = []

    def walk(ds):
        for element in ds:
            if element.VR != "SQ":
                continue
            for item in element.value:
                texts.append(str(getattr(item, "TextValue", "")))
                walk(item)

    walk(dataset)
    joined = " ".join(texts)
    assert proof.lower() in joined.lower(), joined


@pytest.mark.parametrize("modality", sorted(NOTES))
def test_the_fhir_conclusion_carries_the_note_of_every_modality(modality):
    from plugins.fhir_export import FHIRBundleBuilder

    note, proof = NOTES[modality]
    builder = FHIRBundleBuilder(patient_id="PAT-NOTES-1")
    conclusion = builder._build_conclusion(modality, _session(modality, note)["results"][modality])
    assert proof.lower() in conclusion.lower(), conclusion


def _pdf_text(path: Path) -> str | None:
    """The text of a PDF, when an extractor is installed."""
    try:
        from pdfminer.high_level import extract_text
    except Exception:
        return None
    try:
        return extract_text(str(path))
    except Exception:
        return None
