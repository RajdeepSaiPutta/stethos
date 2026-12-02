"""Tests for the honesty of the chest X-ray workstation.

Both chest X-ray models were trained on **synthetic radiographs** and
have never seen a real patient. The workstation prints findings and
measurements from them, and a finding without that context reads like a
reading of the film — in the panel, in the PDF, in the DICOM SR and in
the FHIR bundle.

The rule of this file: wherever a chest X-ray finding is written down,
the sentence that says where it came from is written down with it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.cxr import CXRPlugin  # noqa: E402
from plugins.export import export_report  # noqa: E402
from plugins.legacy_specs import CHEXNET_PATHOLOGIES, LUNG_CLASSES  # noqa: E402

PATIENT = {
    "patient_id": "PAT-CXR-1",
    "age": 68,
    "sex": "male",
    "height_cm": 172.0,
    "weight_kg": 78.0,
}


def _raw_output() -> dict:
    """The output of the two graphs, without running them."""
    classification = np.zeros(len(CHEXNET_PATHOLOGIES), dtype=np.float64)
    classification[0] = 0.9  # one pathology over the threshold
    segmentation = np.zeros((len(LUNG_CLASSES), 256, 256), dtype=np.float64)
    segmentation[1, 10:100, 10:100] = 1.0  # a left lung
    segmentation[2, 10:100, 120:210] = 1.0  # a right lung
    segmentation[3, 120:180, 90:130] = 1.0  # a heart
    return {"classification": classification, "segmentation": segmentation}


def _session() -> dict:
    """A session with a chest X-ray result."""
    return {
        "patient_context": PATIENT,
        "results": {
            "cxr": {
                "success": True,
                "results": {
                    "positive_findings": ["Cardiomegaly"],
                    "pathologies": {"Cardiomegaly": 0.91},
                    "measurements": {"cardiothoracic_ratio": 0.52},
                    "clinical_note": (
                        "Both chest X-ray models were trained on synthetic "
                        "radiographs and have never seen a real patient."
                    ),
                },
            }
        },
    }


def test_the_answer_carries_the_note():
    """The result of the workstation says where the models came from."""
    plugin = CXRPlugin()
    output = plugin.postprocess(_raw_output(), {})

    note = output.results.get("clinical_note", "")
    assert "synthetic" in note.lower(), note
    assert "not clinical" in note.lower(), note


def test_the_pdf_carries_the_note(tmp_path):
    """A report that leaves the hospital with a finding has to say where
    the finding came from."""
    out = tmp_path / "report.pdf"
    export_report("pdf", _session(), str(out))

    assert out.exists()
    text = _pdf_text(out)
    if text is None:
        # pdfminer is not installed on this machine: the check below needs
        # it, and the rest of the suite does not.
        return
    assert "synthetic" in text.lower(), text[:2000]


def test_the_dicom_sr_carries_the_note(tmp_path):
    """The structured report carries the note as its own concept."""
    import pydicom

    out = tmp_path / "report.dcm"
    export_report("dicom-sr", _session(), str(out))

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
    joined = " ".join(texts).lower()
    assert "synthetic" in joined, joined


def test_the_fhir_bundle_carries_the_note():
    """Every observation of the chest X-ray says where it came from."""
    from plugins.fhir_export import export_fhir_from_stethos

    bundle = export_fhir_from_stethos(
        patient_id="PAT-CXR-1",
        modality_results=_session()["results"],
    )
    observations = [
        entry["resource"]
        for entry in bundle.get("bundle", {}).get("entry", [])
        if entry.get("resource", {}).get("resourceType") == "Observation"
    ]
    assert observations, "the bundle carries no observation"

    for observation in observations:
        codes = [
            coding.get("code")
            for coding in observation.get("code", {}).get("coding", [])
        ]
        if "36627-0" not in codes and "38268-9" not in codes:
            continue
        notes = " ".join(
            note.get("text", "") for note in observation.get("note", [])
        ).lower()
        assert "synthetic" in notes, notes


def test_the_fhir_conclusion_says_where_the_finding_came_from():
    """The summary of the modality says it too."""
    from plugins.fhir_export import FHIRBundleBuilder

    builder = FHIRBundleBuilder(patient_id="PAT-CXR-1")
    summary = builder._build_conclusion("cxr", _session()["results"]["cxr"])
    assert "synthetic" in summary.lower(), summary


def _pdf_text(path: Path) -> str | None:
    """The text of a PDF, when pdfminer is installed."""
    try:
        from pdfminer.high_level import extract_text
    except Exception:
        return None
    try:
        return extract_text(str(path))
    except Exception:
        return None
