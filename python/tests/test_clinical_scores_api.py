"""Tests of the clinical-score endpoints and the record store.

A score is a calculator, not a model. These tests hold the API to the
two properties that make it safe to keep a score in a clinical record:

* the result is always computed from the inputs by the sidecar — a
  caller cannot write a number of its own;
* the inputs and the result are stored together, so the calculation can
  be checked later, and every write leaves an audit row.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from api.database import Database, set_database  # noqa: E402
from clinical import SCORE_IDS  # noqa: E402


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


CURB_INPUTS = {
    "confusion": True,
    "urea_gt_7": False,
    "rr_ge_30": False,
    "hypotension": False,
    "age_ge_65": True,
}


def test_the_catalogue_carries_the_form_of_every_score(client):
    response = client.get("/clinical/scores")
    assert response.status_code == 200
    scores = response.json()["scores"]
    assert len(scores) == len(SCORE_IDS)
    ids = {score["id"] for score in scores}
    assert {"curb65", "bode", "gold_abe", "abg", "wells_pe", "gap_ipf"} <= ids
    for score in scores:
        assert score["inputs"]
        for field in score["inputs"]:
            assert field["type"] in ("number", "bool", "choice")


def test_compute_does_not_store_anything(client, database):
    database.upsert_patient({"patient_id": "SC-0"})
    response = client.post("/clinical/scores/curb65", json={"inputs": CURB_INPUTS})
    assert response.status_code == 200
    assert response.json()["result"]["band"] == "moderate"
    assert database.list_clinical_scores("SC-0") == []


def test_unknown_score_is_404(client):
    assert client.post("/clinical/scores/nope", json={"inputs": {}}).status_code == 404


def test_invalid_inputs_are_400(client):
    response = client.post("/clinical/scores/bode", json={"inputs": {"bmi": 25}})
    assert response.status_code == 400
    assert "required" in response.json()["detail"]


def test_a_score_is_stored_with_its_inputs(client, database):
    database.upsert_patient({"patient_id": "SC-1"})
    response = client.post(
        "/patients/SC-1/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS, "author": "dr.test"},
    )
    assert response.status_code == 200
    body = response.json()
    record = body["clinical_score"]
    assert record["patient_id"] == "SC-1"
    assert record["score_id"] == "curb65"
    assert record["score_value"] == 2
    assert record["band"] == "moderate"
    assert record["inputs"] == CURB_INPUTS
    assert record["result"]["components"]
    assert record["author"] == "dr.test"

    stored = database.list_clinical_scores("SC-1")
    assert len(stored) == 1
    assert stored[0]["result"]["score"] == 2


def test_a_class_only_score_is_stored_without_a_zero(client, database):
    """A rule that returns a class, not points, stores no number.

    The PSI class I is a triage category. Writing it as zero points
    would make a reader think the arithmetic had been done and the
    patient had no risk factors.
    """
    database.upsert_patient({"patient_id": "SC-7"})
    inputs = {
        "age": 40, "sex": "male", "nursing_home": False,
        "neoplastic_disease": False, "liver_disease": False,
        "congestive_heart_failure": False, "cerebrovascular_disease": False,
        "renal_disease": False, "altered_mental_status": False,
        "respiratory_rate": 18, "systolic_bp": 120, "temperature_c": 37,
        "heart_rate": 80, "ph": 7.40, "bun_mg_dl": 14,
        "sodium_mmol_l": 140, "glucose_mg_dl": 100,
        "hematocrit_percent": 40, "pao2_mmhg": 90, "spo2_percent": 96,
        "pleural_effusion": False,
    }
    response = client.post(
        "/patients/SC-7/clinical-scores",
        json={"score_id": "psi", "inputs": inputs},
    )
    assert response.status_code == 200
    record = response.json()["clinical_score"]
    assert record["score_value"] is None
    assert record["band"] == "Class I"
    assert record["result"]["score"] is None
    assert record["result"]["score_display"] == "Class I"

    bundle = client.post(
        "/export/fhir",
        json={"patient_id": "SC-7", "modality_results": {}},
    )
    assert bundle.status_code == 200
    assert "Class I" in bundle.text


def test_the_save_endpoint_cannot_be_told_a_score(client, database):
    """The caller sends inputs; the sidecar computes the result."""
    database.upsert_patient({"patient_id": "SC-2"})
    response = client.post(
        "/patients/SC-2/clinical-scores",
        json={
            "score_id": "curb65",
            "inputs": CURB_INPUTS,
            "patient_id": "IGNORED",
            "result": {"score": 0, "band": "low"},
        },
    )
    assert response.status_code == 200
    record = response.json()["clinical_score"]
    assert record["patient_id"] == "SC-2"
    assert record["score_value"] == 2
    assert record["band"] == "moderate"


def test_a_score_for_an_unknown_patient_is_refused(client):
    response = client.post(
        "/patients/NOPE/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS},
    )
    assert response.status_code == 400
    assert "no patient" in response.json()["detail"]


def test_the_timeline_carries_the_scores(client, database):
    database.upsert_patient({"patient_id": "SC-3"})
    client.post(
        "/patients/SC-3/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS},
    )
    timeline = client.get("/patients/SC-3/timeline").json()
    assert len(timeline["clinical_scores"]) == 1
    assert timeline["clinical_scores"][0]["score_id"] == "curb65"

    patient = client.get("/patients/SC-3").json()
    assert len(patient["clinical_scores"]) == 1


def test_deleting_a_score_keeps_the_audit_row(client, database):
    database.upsert_patient({"patient_id": "SC-4"})
    created = client.post(
        "/patients/SC-4/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS},
    ).json()["clinical_score"]

    response = client.delete(f"/patients/SC-4/clinical-scores/{created['id']}")
    assert response.status_code == 200
    assert database.list_clinical_scores("SC-4") == []

    entries = database.list_audit(50)
    assert any(
        entry["entity"] == "clinical_score" and entry["action"] == "delete"
        for entry in entries
    )


def test_deleting_a_score_of_another_patient_is_404(client, database):
    database.upsert_patient({"patient_id": "SC-5"})
    database.upsert_patient({"patient_id": "SC-6"})
    created = client.post(
        "/patients/SC-5/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS},
    ).json()["clinical_score"]
    response = client.delete(f"/patients/SC-6/clinical-scores/{created['id']}")
    assert response.status_code == 404
    assert len(database.list_clinical_scores("SC-5")) == 1


def test_the_migration_adds_the_table_to_an_existing_database(tmp_path):
    """A database written by the previous version gets the table."""
    import sqlite3

    path = tmp_path / "old.db"
    store = Database(path)
    store.migrate()
    connection = sqlite3.connect(path)
    # Simulate a database that stopped at version 2.
    connection.execute("DELETE FROM schema_migrations WHERE version = 3")
    connection.execute("DROP TABLE clinical_score")
    connection.commit()
    connection.close()

    reopened = Database(path)
    reopened.migrate()
    connection = sqlite3.connect(path)
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    connection.close()
    assert "clinical_score" in tables
