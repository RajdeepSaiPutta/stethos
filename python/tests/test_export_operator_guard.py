"""A locked workstation does not export.

The export is the one operation of the app that carries the data of a
patient **out** of the app and onto the disk, in a file that the
encryption of the record does not cover.  It writes a row into the
audit trail, so it is a write of the record of the patient, and it asks
for the operator the same way every other write does.

These tests check the refusal and the way through it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A client of the sidecar with a store of its own."""
    monkeypatch.setenv("STETHOS_DB_PATH", str(tmp_path / "store.db"))
    monkeypatch.setenv("STETHOS_OPERATOR_FILE", str(tmp_path / "operators.json"))

    from fastapi.testclient import TestClient

    from api import main
    from api.database import set_database

    # The store is a module-level object, so a test that points it
    # somewhere else has to put the old one back when it is done.
    set_database(None)
    try:
        yield TestClient(main.app)
    finally:
        set_database(None)


def _lock(client) -> dict:
    """Put an operator on the workstation and return the session."""
    answer = client.post(
        "/session/setup",
        json={"display_name": "Dr A. Clinician", "pin": "246810"},
    )
    assert answer.status_code == 200
    return answer.json()


def _patient(client, headers: dict) -> str:
    """Write one patient into the record."""
    answer = client.post(
        "/patients",
        json={"patient_id": "P-EXPORT-1", "age": 68, "sex": "male"},
        headers=headers,
    )
    assert answer.status_code == 200
    return "P-EXPORT-1"


# -- the refusals ------------------------------------------------------------

EXPORT_ROUTES = [
    "/patients/P-EXPORT-1/export/csv",
    "/patients/P-EXPORT-1/export/pdf",
    "/patients/P-EXPORT-1/export/zip",
    "/patients/P-EXPORT-1/export/visit-note",
]


@pytest.mark.parametrize("route", EXPORT_ROUTES)
def test_an_export_of_a_patient_is_refused_on_a_locked_workstation(client, route):
    session = _lock(client)

    refused = client.post(route)
    assert refused.status_code == 401, f"{route} was allowed on a locked workstation"
    assert "locked" in refused.json()["detail"].lower()


def test_the_report_export_is_refused_on_a_locked_workstation(client, tmp_path):
    _lock(client)

    refused = client.post(
        "/export",
        json={
            "format": "json",
            "data": {"a": 1},
            "output_path": str(tmp_path / "report.json"),
        },
    )
    assert refused.status_code == 401
    assert "locked" in refused.json()["detail"].lower()


def test_the_fhir_export_is_refused_on_a_locked_workstation(client):
    _lock(client)

    refused = client.post(
        "/export/fhir",
        json={"patient_id": "P-EXPORT-1", "modality_results": {}},
    )
    assert refused.status_code == 401
    assert "locked" in refused.json()["detail"].lower()


CURB65_INPUTS = {
    "confusion": False,
    "urea_gt_7": False,
    "rr_ge_30": False,
    "hypotension": False,
    "age_ge_65": True,
}


def test_the_removal_of_a_score_is_refused_on_a_locked_workstation(client):
    session = _lock(client)
    _patient(client, {"x-stethos-operator": session["token"]})

    saved = client.post(
        "/patients/P-EXPORT-1/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB65_INPUTS},
        headers={"x-stethos-operator": session["token"]},
    )
    assert saved.status_code == 200
    record_id = saved.json()["clinical_score"]["id"]

    refused = client.delete(f"/patients/P-EXPORT-1/clinical-scores/{record_id}")
    assert refused.status_code == 401
    assert "locked" in refused.json()["detail"].lower()


# -- the way through ---------------------------------------------------------


def test_an_export_with_an_operator_goes_through(client):
    session = _lock(client)
    headers = {"x-stethos-operator": session["token"]}
    _patient(client, headers)

    for route in ("/patients/P-EXPORT-1/export/csv", "/patients/P-EXPORT-1/export/pdf"):
        accepted = client.post(route, headers=headers)
        assert accepted.status_code == 200, f"{route} was refused: {accepted.text[:200]}"


def test_the_report_export_with_an_operator_goes_through(client, tmp_path):
    session = _lock(client)

    accepted = client.post(
        "/export",
        json={
            "format": "json",
            "data": {"a": 1},
            "output_path": str(tmp_path / "report.json"),
        },
        headers={"x-stethos-operator": session["token"]},
    )
    assert accepted.status_code == 200


def test_the_removal_of_a_score_with_an_operator_goes_through(client):
    session = _lock(client)
    headers = {"x-stethos-operator": session["token"]}
    _patient(client, headers)

    saved = client.post(
        "/patients/P-EXPORT-1/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB65_INPUTS},
        headers=headers,
    )
    assert saved.status_code == 200
    record_id = saved.json()["clinical_score"]["id"]

    accepted = client.delete(f"/patients/P-EXPORT-1/clinical-scores/{record_id}", headers=headers)
    assert accepted.status_code == 200
    assert accepted.json()["deleted"] == record_id


# -- the unattended workstation ----------------------------------------------


def test_a_workstation_without_an_operator_exports(client):
    """A fresh workstation is unattended, and it is usable."""
    _patient(client, {})

    accepted = client.post("/patients/P-EXPORT-1/export/csv")
    assert accepted.status_code == 200


def test_the_export_names_the_operator_in_the_trail(client):
    session = _lock(client)
    headers = {"x-stethos-operator": session["token"]}
    _patient(client, headers)

    client.post("/patients/P-EXPORT-1/export/csv", headers=headers)

    entries = client.get("/audit").json()["entries"]
    exports = [entry for entry in entries if entry.get("action") == "export"]
    assert exports, "the export left no row in the trail"
    assert exports[0].get("operator") == session["operator"]["id"]
