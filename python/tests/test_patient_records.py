"""Tests for the patient record store (W2-01, W2-02, W2-03).

The store is the copy of the record that belongs to the machine. These
tests check the three things that matter for a clinical record:

* it survives a restart of the sidecar (it is a file on the disk),
* a study never belongs to nobody (the patient is written first),
* and everything that happens to it is written down (the audit trail).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from api.database import Database, default_database_path, set_database  # noqa: E402


@pytest.fixture()
def database(tmp_path) -> Database:
    store = Database(tmp_path / "records.db")
    store.migrate()
    set_database(store)
    yield store
    set_database(None)


def test_the_database_is_a_file_that_survives_a_restart(tmp_path):
    path = tmp_path / "records.db"
    first = Database(path)
    first.migrate()
    first.upsert_patient({"patient_id": "P-1", "age": 68, "sex": "male"})

    # A new process opens the same file.
    second = Database(path)
    second.migrate()
    patient = second.get_patient("P-1")
    assert patient is not None
    assert patient["age"] == 68
    assert patient["sex"] == "male"


def test_the_migrations_are_applied_once(tmp_path):
    store = Database(tmp_path / "records.db")
    assert store.migrate() >= 1
    # The second call finds the versions that are already applied.
    assert store.migrate() == 0


def test_a_patient_is_written_and_read_back(database):
    written = database.upsert_patient(
        {
            "patient_id": "P-2",
            "age": 61,
            "sex": "female",
            "height_cm": 165.0,
            "weight_kg": 70.0,
            "medications": ["salbutamol"],
        }
    )
    assert written["patient_id"] == "P-2"
    assert written["medications"] == ["salbutamol"]
    assert written["allergies"] == []

    # Writing the same patient again changes the row, it does not
    # create a second one.
    database.upsert_patient({"patient_id": "P-2", "age": 62})
    patients = database.list_patients()
    assert len(patients) == 1
    assert patients[0]["age"] == 62
    # The fields that were not given again keep their value.
    assert patients[0]["sex"] == "female"


def test_a_study_of_an_unknown_patient_writes_the_patient_first(database):
    study = database.add_study(
        {"patient_id": "P-3", "modality": "spirometry", "summary": "obstructive"}
    )
    assert study["id"]
    patient = database.get_patient("P-3")
    assert patient is not None
    studies = database.list_studies("P-3")
    assert len(studies) == 1
    assert studies[0]["modality"] == "spirometry"


def test_the_measurements_keep_the_measured_flag(database):
    database.upsert_patient({"patient_id": "P-4"})
    database.add_observations(
        [
            {
                "patient_id": "P-4",
                "code": "19905-7",
                "display": "FEV1",
                "value": 1.7,
                "unit": "L",
                "measured": True,
                "observed_at": "2026-01-01T09:00:00+00:00",
            },
            {
                "patient_id": "P-4",
                "code": "ct-quant-lav-percent",
                "value": 12.3,
                "unit": "%",
                "measured": False,
                "observed_at": "2026-01-01T09:00:00+00:00",
            },
        ]
    )
    observations = database.list_observations("P-4")
    assert len(observations) == 2
    by_code = {observation["code"]: observation for observation in observations}
    assert by_code["19905-7"]["measured"] is True
    assert by_code["19905-7"]["unit"] == "L"
    # The estimate of a model is stored as an estimate.
    assert by_code["ct-quant-lav-percent"]["measured"] is False

    only_measured = database.list_observations("P-4", "19905-7")
    assert len(only_measured) == 1


def test_the_measurements_come_back_in_the_order_they_were_made(database):
    database.upsert_patient({"patient_id": "P-5"})
    for index, day in enumerate(("2026-01-01", "2026-04-01", "2026-09-01")):
        database.add_observations(
            [
                {
                    "patient_id": "P-5",
                    "code": "19905-7",
                    "value": float(index),
                    "observed_at": f"{day}T09:00:00+00:00",
                }
            ]
        )
    values = [
        observation["value"]
        for observation in database.list_observations("P-5", "19905-7")
    ]
    assert values == [0.0, 1.0, 2.0]


def test_deleting_a_patient_takes_the_record_with_it(database):
    database.upsert_patient({"patient_id": "P-6"})
    database.add_study({"patient_id": "P-6", "modality": "cxr"})
    database.add_observations(
        [{"patient_id": "P-6", "code": "19905-7", "value": 1.0}]
    )

    assert database.delete_patient("P-6") is True
    assert database.get_patient("P-6") is None
    assert database.list_studies("P-6") == []
    assert database.list_observations("P-6") == []
    # A patient that was never there cannot be deleted twice.
    assert database.delete_patient("P-6") is False


def test_everything_that_happens_is_written_down(database):
    database.upsert_patient({"patient_id": "P-7"})
    database.upsert_patient({"patient_id": "P-7", "age": 70})
    database.add_study({"patient_id": "P-7", "modality": "breath"})
    database.add_report({"patient_id": "P-7", "kind": "pdf", "path": "/tmp/report.pdf"})
    database.delete_patient("P-7")

    actions = [entry["action"] for entry in database.list_audit()]
    assert "create" in actions
    assert "update" in actions
    assert "record" in actions
    assert "export" in actions
    assert "delete" in actions


def test_the_path_of_the_store_can_be_moved(tmp_path, monkeypatch):
    monkeypatch.setenv("STETHOS_DB_PATH", str(tmp_path / "elsewhere" / "records.db"))
    assert default_database_path() == tmp_path / "elsewhere" / "records.db"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_file_of_the_record_belongs_to_the_user_alone(tmp_path):
    # The record holds identifiable data: the file must not be readable
    # by the other accounts of the machine, whatever the umask of the
    # shell that started the sidecar happened to be.
    path = tmp_path / "records.db"
    store = Database(path)
    store.migrate()
    store.upsert_patient({"patient_id": "P-8", "age": 68})

    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700


# -- the endpoints -----------------------------------------------------------


def test_the_endpoints_write_and_read_the_record(database):
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)

    response = client.post(
        "/patients",
        json={"patient_id": "E-1", "age": 58, "sex": "female", "weight_kg": 64.0},
    )
    assert response.status_code == 200
    assert response.json()["patient"]["patient_id"] == "E-1"

    response = client.get("/patients")
    assert response.status_code == 200
    assert [p["patient_id"] for p in response.json()["patients"]] == ["E-1"]

    response = client.post(
        "/studies",
        json={"patient_id": "E-1", "modality": "spirometry", "summary": "normal"},
    )
    assert response.status_code == 200
    study_id = response.json()["study"]["id"]

    response = client.post(
        "/observations",
        json=[
            {
                "patient_id": "E-1",
                "study_id": study_id,
                "code": "19900-8",
                "display": "FVC",
                "value": 3.4,
                "unit": "L",
                "measured": True,
            }
        ],
    )
    assert response.status_code == 200
    assert response.json()["written"] == 1

    response = client.get("/patients/E-1/timeline")
    assert response.status_code == 200
    timeline = response.json()
    assert len(timeline["studies"]) == 1
    assert len(timeline["observations"]) == 1
    assert timeline["observations"][0]["unit"] == "L"

    # A report that was exported is part of the record, so the document
    # can be found again; the timeline carries it.
    response = client.post(
        "/reports",
        json={
            "patient_id": "E-1",
            "kind": "pdf",
            "study_id": study_id,
            "path": "/tmp/stethos-report.pdf",
        },
    )
    assert response.status_code == 200
    assert response.json()["report"]["kind"] == "pdf"

    timeline = client.get("/patients/E-1/timeline").json()
    assert len(timeline["reports"]) == 1
    assert timeline["reports"][0]["path"] == "/tmp/stethos-report.pdf"

    response = client.get("/patients/does-not-exist")
    assert response.status_code == 404
