"""Tests for the care plan of a patient (W2-05).

A care plan states clinical **intent**: what is going to be done for
this patient and why. The app cannot infer intent — a model that
proposed a treatment would be making a clinical decision — so the plan
is written by the clinician.

The tests check the three things that matter here:

* the plan is kept as it was written, and it is written down at all
  (the audit trail),
* a patient without a plan gets a bundle **without** a CarePlan: the
  app never invents one,
* and the plan that is in the record is the plan that goes into the
  export.
"""

from __future__ import annotations

import sys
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


def _spirometry_result() -> dict:
    """A result that really ran, so that a bundle is written at all."""
    return {
        "success": True,
        "results": {
            "measured_values": {"FVC": 2.9, "FEV1": 1.7},
            "pattern": "Restrictive",
        },
        "metadata": {"model": "spirometry_v1"},
        "inference_time_ms": 2.0,
    }


# -- the store ----------------------------------------------------------------


def test_a_plan_is_kept_as_it_was_written(database):
    database.upsert_patient({"patient_id": "CP-1"})
    written = database.upsert_care_plan(
        {
            "patient_id": "CP-1",
            "intent": "Start an inhaled corticosteroid and review in six weeks.",
            "title": "Asthma follow-up",
            "author": "Dr A. Clinician",
        }
    )
    assert written["intent"].startswith("Start an inhaled corticosteroid")
    assert written["title"] == "Asthma follow-up"
    assert written["author"] == "Dr A. Clinician"
    assert written["status"] == "active"

    plans = database.list_care_plans("CP-1")
    assert len(plans) == 1
    assert plans[0]["intent"] == written["intent"]


def test_a_plan_without_an_intent_is_refused(database):
    database.upsert_patient({"patient_id": "CP-2"})
    with pytest.raises(ValueError):
        database.upsert_care_plan({"patient_id": "CP-2", "intent": "   "})
    # And nothing was written.
    assert database.list_care_plans("CP-2") == []


def test_writing_the_plan_again_updates_it_and_keeps_one_plan(database):
    database.upsert_patient({"patient_id": "CP-3"})
    first = database.upsert_care_plan(
        {"patient_id": "CP-3", "intent": "Repeat the spirometry in six weeks."}
    )
    second = database.upsert_care_plan(
        {
            "id": first["id"],
            "patient_id": "CP-3",
            "intent": "Repeat the spirometry in three months.",
        }
    )
    assert second["id"] == first["id"]
    assert len(database.list_care_plans("CP-3")) == 1
    assert database.latest_care_plan("CP-3")["intent"].endswith("three months.")


def test_a_plan_that_is_not_active_is_not_the_plan_of_the_patient(database):
    database.upsert_patient({"patient_id": "CP-4"})
    plan = database.upsert_care_plan(
        {"patient_id": "CP-4", "intent": "A plan that was withdrawn."}
    )
    database.upsert_care_plan(
        {
            "id": plan["id"],
            "patient_id": "CP-4",
            "intent": "A plan that was withdrawn.",
            "status": "revoked",
        }
    )
    # The plan is still in the record ...
    assert len(database.list_care_plans("CP-4")) == 1
    assert database.list_care_plans("CP-4")[0]["status"] == "revoked"
    # ... but it is not the plan that belongs in an export.
    assert database.latest_care_plan("CP-4") is None


def test_the_plan_goes_with_the_patient_and_the_audit_keeps_the_fact(database):
    database.upsert_patient({"patient_id": "CP-5"})
    database.upsert_care_plan({"patient_id": "CP-5", "intent": "A plan."})
    assert database.delete_patient("CP-5") is True
    assert database.list_care_plans("CP-5") == []
    actions = [(entry["action"], entry["entity"]) for entry in database.list_audit()]
    assert ("record", "care_plan") in actions
    assert ("delete", "patient") in actions


# -- the endpoints ------------------------------------------------------------


def test_the_endpoints_write_and_read_the_plan(client):
    client.post("/patients", json={"patient_id": "CP-6", "age": 41})

    response = client.post(
        "/patients/CP-6/care-plans",
        json={
            "intent": "Check the inhaler technique at every visit.",
            "title": "Inhaler technique",
            "author": "Dr A. Clinician",
        },
    )
    assert response.status_code == 200
    plan = response.json()["care_plan"]
    assert plan["patient_id"] == "CP-6"
    assert plan["intent"].startswith("Check the inhaler technique")

    response = client.get("/patients/CP-6/care-plans")
    assert response.status_code == 200
    assert len(response.json()["care_plans"]) == 1

    response = client.get("/patients/CP-6")
    assert response.status_code == 200
    assert len(response.json()["care_plans"]) == 1


def test_a_plan_without_an_intent_is_refused_by_the_endpoint(client):
    client.post("/patients", json={"patient_id": "CP-7"})
    response = client.post("/patients/CP-7/care-plans", json={"intent": ""})
    assert response.status_code == 400


# -- the export ---------------------------------------------------------------


def _care_plans(bundle: dict) -> list:
    return [
        entry["resource"]
        for entry in bundle.get("entry", [])
        if entry.get("resource", {}).get("resourceType") == "CarePlan"
    ]


def test_a_bundle_without_a_plan_carries_no_care_plan(client):
    client.post("/patients", json={"patient_id": "CP-8"})
    response = client.post(
        "/export/fhir",
        json={
            "patient_id": "CP-8",
            "modality_results": {"spirometry": _spirometry_result()},
            "patient_context": {"patient_id": "CP-8", "sex": "male"},
        },
    )
    assert response.status_code == 200
    bundle = response.json()["bundle"]
    # The bundle holds the report of the measurement ...
    assert any(
        entry["resource"]["resourceType"] == "DiagnosticReport"
        for entry in bundle["entry"]
    )
    # ... and no plan, because nobody wrote one.
    assert _care_plans(bundle) == []


def test_the_plan_of_the_record_goes_into_the_bundle(client):
    client.post("/patients", json={"patient_id": "CP-9"})
    client.post(
        "/patients/CP-9/care-plans",
        json={
            "intent": "Continue the current therapy and repeat the spirometry in six weeks.",
            "title": "Follow-up plan",
            "author": "Dr A. Clinician",
        },
    )

    response = client.post(
        "/export/fhir",
        json={
            "patient_id": "CP-9",
            "modality_results": {"spirometry": _spirometry_result()},
            "patient_context": {"patient_id": "CP-9", "sex": "male"},
        },
    )
    assert response.status_code == 200
    plans = _care_plans(response.json()["bundle"])
    assert len(plans) == 1
    plan = plans[0]
    assert plan["status"] == "active"
    assert plan["intent"] == "plan"
    assert plan["description"].startswith("Continue the current therapy")
    assert plan["title"] == "Follow-up plan"
    assert plan["author"]["display"] == "Dr A. Clinician"
    assert plan["subject"]["reference"] == "Patient/CP-9"
    # The plan points at the encounter of the bundle, and it has no
    # activity: nobody wrote one down.
    assert plan["encounter"]["reference"].startswith("Encounter/")
    assert "activity" not in plan


def test_the_plan_that_is_sent_wins_over_the_one_of_the_record(client):
    client.post("/patients", json={"patient_id": "CP-10"})
    client.post(
        "/patients/CP-10/care-plans",
        json={"intent": "The plan of the record."},
    )
    response = client.post(
        "/export/fhir",
        json={
            "patient_id": "CP-10",
            "modality_results": {"spirometry": _spirometry_result()},
            "patient_context": {"patient_id": "CP-10"},
            "care_plan": {"intent": "The plan that was sent."},
        },
    )
    plans = _care_plans(response.json()["bundle"])
    assert len(plans) == 1
    assert plans[0]["description"] == "The plan that was sent."


def test_the_report_export_carries_the_plan(tmp_path):
    """The PDF/JSON/DICOM path takes the same payload as the FHIR one."""
    from plugins.export import export_report

    output = tmp_path / "report.fhir.json"
    export_report(
        "fhir",
        {
            "patient_context": {"patient_id": "CP-11", "sex": "male"},
            "results": {"spirometry": _spirometry_result()},
            "care_plan": {"intent": "A plan in the report export."},
        },
        str(output),
    )
    import json

    payload = json.loads(output.read_text(encoding="utf-8"))
    plans = _care_plans(payload["bundle"])
    assert len(plans) == 1
    assert plans[0]["description"] == "A plan in the report export."
