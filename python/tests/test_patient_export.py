"""Tests of the longitudinal exports of a patient.

The record of one patient is exported as a PDF, two CSVs and a ZIP that
carries all of them together with the FHIR bundle and one report per
examination. The tests check that each artefact really is what it says,
that the measured/estimate distinction survives, and that the export is
written down in the audit trail.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
import hashlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from api.database import Database, set_database  # noqa: E402


@pytest.fixture()
def database(tmp_path) -> Database:
    store = Database(tmp_path / "records.db")
    store.migrate()
    set_database(store)
    yield store
    set_database(None)


@pytest.fixture()
def client(database):
    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)


def _seed(database: Database) -> None:
    database.upsert_patient(
        {
            "patient_id": "EXP-1",
            "age": 64,
            "sex": "male",
            "height_cm": 172,
            "weight_kg": 78,
            "bmi": 26.4,
            "medications": ["tiotropium"],
            "comorbidities": ["COPD"],
        }
    )
    study = database.add_study(
        {
            "patient_id": "EXP-1",
            "modality": "spirometry",
            "performed_at": "2026-11-20T09:15:00+00:00",
            "source": "spirometer",
            "summary": "Obstructive · GOLD 2",
            "result": {
                "measured_values": {"FVC": 2.9, "FEV1": 1.7},
                "pattern": "Obstructive",
                "gold_stage": "GOLD 2",
                "fev1_fvc_ratio": 0.586,
            },
        }
    )
    database.add_observations(
        [
            {
                "patient_id": "EXP-1",
                "study_id": study["id"],
                "code": "19905-7",
                "display": "FEV1",
                "value": 1.7,
                "unit": "L",
                "measured": True,
                "observed_at": "2026-11-20T09:15:00+00:00",
            },
            {
                "patient_id": "EXP-1",
                "study_id": study["id"],
                "code": "19900-8",
                "display": "FVC",
                "value": 2.9,
                "unit": "L",
                "measured": True,
                "observed_at": "2026-11-20T09:15:00+00:00",
            },
            {
                "patient_id": "EXP-1",
                "study_id": study["id"],
                "code": "19905-7",
                "display": "FEV1 (model estimate)",
                "value": 1.6,
                "unit": "L",
                "measured": False,
                "observed_at": "2026-11-20T09:15:00+00:00",
            },
        ]
    )
    database.upsert_care_plan(
        {
            "patient_id": "EXP-1",
            "intent": "Start LABA/LAMA, review in three months, smoking cessation referral.",
            "author": "dr.test",
            "status": "active",
        }
    )
    from clinical import compute

    result = compute(
        "curb65",
        {
            "confusion": False,
            "urea_gt_7": False,
            "rr_ge_30": False,
            "hypotension": False,
            "age_ge_65": True,
        },
    )
    database.add_clinical_score(
        {
            "patient_id": "EXP-1",
            "score_id": "curb65",
            "name": result["name"],
            "inputs": {
                "confusion": False,
                "urea_gt_7": False,
                "rr_ge_30": False,
                "hypotension": False,
                "age_ge_65": True,
            },
            "result": result,
            "author": "dr.test",
        }
    )


def test_csv_carries_every_measurement_and_its_source(client, database):
    _seed(database)
    response = client.post("/patients/EXP-1/export/csv")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "attachment" in response.headers["content-disposition"]

    text = response.content.decode("utf-8-sig")
    lines = text.strip().splitlines()
    assert lines[0].startswith("patient_id,observed_at,code,display,value,unit,source")
    assert "measured" in text
    assert "estimate" in text
    assert len(lines) == 4  # header + three observations


def test_longitudinal_pdf_is_a_pdf(client, database):
    _seed(database)
    response = client.post("/patients/EXP-1/export/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert len(response.content) > 4000


def test_the_longitudinal_pdf_carries_the_note_of_the_finding(client, database):
    """The record of a patient carries the sentence of its modality.

    The longitudinal PDF is the document that leaves the building with
    the history of a patient: a finding without the note that says where
    it came from is a reading of the patient that nobody made.
    """
    _seed(database)
    database.add_study(
        {
            "patient_id": "EXP-1",
            "modality": "cxr",
            "performed_at": "2026-11-21T10:00:00+00:00",
            "source": "chest-radiograph.png",
            "summary": "1 finding: Cardiomegaly",
            "result": {
                "positive_findings": ["Cardiomegaly"],
                "measurements": {"cardiothoracic_ratio": 0.52},
                "clinical_note": (
                    "Both chest X-ray models were trained on synthetic "
                    "radiographs and have never seen a real patient."
                ),
            },
        }
    )

    response = client.post("/patients/EXP-1/export/pdf")
    assert response.status_code == 200

    text = _pdf_text(response.content)
    if text is None:
        pytest.skip("no PDF text extractor on this machine")
    assert "Cardiomegaly" in text
    assert "synthetic" in text and "radiographs" in text, text[:4000]


def _pdf_text(content: bytes) -> str | None:
    """The text of a PDF, when an extractor is installed."""
    try:
        from pdfminer.high_level import extract_text
    except Exception:
        return None
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".pdf") as handle:
        handle.write(content)
        handle.flush()
        try:
            return extract_text(handle.name)
        except Exception:
            return None


def test_zip_holds_every_artefact(client, database):
    _seed(database)
    response = client.post("/patients/EXP-1/export/zip")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "record-summary.pdf" in names
        assert "observations.csv" in names
        assert "clinical-scores.csv" in names
        assert "patient.json" in names
        assert "fhir-bundle.json" in names
        assert "README.txt" in names
        assert any(name.startswith("studies/") for name in names)

        assert archive.read("record-summary.pdf").startswith(b"%PDF")

        bundle = json.loads(archive.read("fhir-bundle.json"))
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "collection"
        resources = [entry["resource"]["resourceType"] for entry in bundle["entry"]]
        assert "Patient" in resources
        assert "DiagnosticReport" in resources

        scores = archive.read("clinical-scores.csv").decode("utf-8-sig")
        assert "curb65" in scores
        assert "Lim WS" in scores

        record = json.loads(archive.read("patient.json"))
        assert record["patient"]["patient_id"] == "EXP-1"
        assert len(record["observations"]) == 3
        assert record["care_plans"][0]["intent"].startswith("Start LABA/LAMA")


def test_exports_are_written_down_with_a_hash(client, database):
    _seed(database)
    for kind in ("csv", "pdf", "zip"):
        assert client.post(f"/patients/EXP-1/export/{kind}").status_code == 200

    reports = database.list_reports("EXP-1")
    kinds = {report["kind"] for report in reports}
    assert kinds == {"csv", "longitudinal-pdf", "zip"}
    for report in reports:
        assert report["path"]
        assert len(report["sha256"]) == 64


def test_export_of_an_unknown_patient_is_404(client, database):
    for kind in ("csv", "pdf", "zip"):
        assert client.post(f"/patients/NOPE/export/{kind}").status_code == 404


def test_an_export_is_not_a_get(client, database):
    """An export has an effect, so it is not something a page can ask
    for by loading an address.

    A GET that writes a file and adds a row to the audit trail can be
    triggered by any page in the user's browser - by an image whose
    source is the address of the export - and the sidecar would carry
    it out. The verb is POST, and a GET is refused.
    """
    _seed(database)
    for kind in ("csv", "pdf", "zip"):
        response = client.get(f"/patients/EXP-1/export/{kind}")
        assert response.status_code == 405


def test_two_exports_in_the_same_moment_do_not_overwrite_each_other(
    client, database
):
    """Every export gets a file of its own.

    The name of the file carries a timestamp with a resolution of a
    second. Two exports made within the same second would write over
    each other, and the audit trail would then describe a file whose
    content had changed underneath it.
    """
    _seed(database)

    first = client.post("/patients/EXP-1/export/csv")
    second = client.post("/patients/EXP-1/export/csv")
    assert first.status_code == 200
    assert second.status_code == 200

    first_name = first.headers["content-disposition"]
    second_name = second.headers["content-disposition"]
    assert first_name != second_name

    reports = database.list_reports("EXP-1")
    paths = {report["path"] for report in reports}
    assert len(paths) == len(reports), "two exports shared one file"


def test_every_export_is_written_down_with_its_own_hash(client, database):
    """The audit trail points at the file that was written."""
    _seed(database)
    client.post("/patients/EXP-1/export/csv")
    client.post("/patients/EXP-1/export/csv")

    reports = database.list_reports("EXP-1")
    assert len(reports) >= 2
    for report in reports:
        path = Path(report["path"])
        assert path.exists()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert report["sha256"] == digest

    # Two exports of the same record hold the same content, so their
    # hashes are the same - the hash says what the file holds, not when
    # it was written. The files themselves are two.
    csv_reports = [report for report in reports if report["kind"] == "csv"]
    assert len({report["path"] for report in csv_reports}) == len(csv_reports)


def test_an_empty_record_still_exports(client, database):
    database.upsert_patient({"patient_id": "EMPTY-1"})
    assert client.post("/patients/EMPTY-1/export/csv").status_code == 200
    assert client.post("/patients/EMPTY-1/export/pdf").status_code == 200
    response = client.post("/patients/EMPTY-1/export/zip")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "record-summary.pdf" in archive.namelist()
        assert "observations.csv" in archive.namelist()


def test_fhir_bundle_carries_a_score_as_derived_and_not_as_a_measurement(
    client, database
):
    _seed(database)
    response = client.post("/patients/EXP-1/export/zip")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        bundle = json.loads(archive.read("fhir-bundle.json"))

    observations = [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "Observation"
    ]
    score = next(
        observation
        for observation in observations
        if observation["code"]["coding"][0]["code"] == "clinical-score-curb65"
    )
    assert score["valueQuantity"]["value"] == 1
    note = " ".join(part["text"] for part in score.get("note", []))
    assert "Derived" in note
    assert "not a measurement" in note
    assert "Lim WS" in note


def test_a_rule_without_a_number_is_carried_as_a_string(client, database):
    database.upsert_patient({"patient_id": "EXP-2"})
    from clinical import compute

    inputs = {
        "moderate_exacerbations": 0,
        "hospitalised_exacerbation": True,
        "cat": 22,
        "mmrc": 2,
    }
    result = compute("gold_abe", inputs)
    database.add_clinical_score(
        {
            "patient_id": "EXP-2",
            "score_id": "gold_abe",
            "name": result["name"],
            "inputs": inputs,
            "result": result,
        }
    )
    response = client.post("/patients/EXP-2/export/zip")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        bundle = json.loads(archive.read("fhir-bundle.json"))
    observations = [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] == "Observation"
    ]
    score = next(
        observation
        for observation in observations
        if observation["code"]["coding"][0]["code"] == "clinical-score-gold_abe"
    )
    assert score["valueString"] == "E"
    assert "valueQuantity" not in score
