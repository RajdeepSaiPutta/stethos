"""Tests that a write may not take over the record of another patient.

The store is a clinical record. A write may name the identifier of an
existing row - that is how a record is updated rather than duplicated -
but only when that row belongs to the patient the write is about.

Without this rule, naming the identifier of another patient's row
replaced it: the write succeeded, the other patient's record was gone,
and the audit trail showed an ordinary write rather than a deletion.
The delete endpoint has always checked this; every write now does too.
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


CURB_INPUTS = {
    "confusion": True,
    "urea_gt_7": False,
    "rr_ge_30": False,
    "hypotension": False,
    "age_ge_65": True,
}


def test_a_score_of_another_patient_cannot_be_overwritten(client, database):
    """Naming another patient's score id must not replace their score."""
    database.upsert_patient({"patient_id": "OWN-A"})
    database.upsert_patient({"patient_id": "OWN-B"})

    a = client.post(
        "/patients/OWN-A/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS, "author": "dr.a"},
    ).json()["clinical_score"]

    response = client.post(
        "/patients/OWN-B/clinical-scores",
        json={
            "score_id": "curb65",
            "inputs": CURB_INPUTS,
            "id": a["id"],
            "author": "dr.b",
        },
    )
    assert response.status_code == 400
    assert "another patient" in response.json()["detail"]

    # The other patient's score is intact, with its author and its id.
    survivors = database.list_clinical_scores("OWN-A")
    assert len(survivors) == 1
    assert survivors[0]["id"] == a["id"]
    assert survivors[0]["author"] == "dr.a"
    assert database.list_clinical_scores("OWN-B") == []


def test_a_care_plan_of_another_patient_cannot_be_overwritten(client, database):
    """A clinician's written plan may not be replaced by a write about
    a different patient."""
    database.upsert_patient({"patient_id": "OWN-C"})
    database.upsert_patient({"patient_id": "OWN-D"})

    a = client.post(
        "/patients/OWN-C/care-plans",
        json={"intent": "the plan the clinician wrote", "author": "dr.c"},
    ).json()["care_plan"]

    response = client.post(
        "/patients/OWN-D/care-plans",
        json={
            "intent": "a different plan",
            "author": "dr.d",
            "id": a["id"],
        },
    )
    assert response.status_code == 400
    assert "another patient" in response.json()["detail"]

    survivors = database.list_care_plans("OWN-C")
    assert len(survivors) == 1
    assert survivors[0]["id"] == a["id"]
    assert survivors[0]["intent"] == "the plan the clinician wrote"
    assert survivors[0]["author"] == "dr.c"
    assert database.list_care_plans("OWN-D") == []


def test_a_study_of_another_patient_cannot_be_overwritten(client, database):
    database.upsert_patient({"patient_id": "OWN-E"})
    database.upsert_patient({"patient_id": "OWN-F"})

    a = client.post(
        "/studies",
        json={"patient_id": "OWN-E", "modality": "spirometry", "summary": "the real study"},
    ).json()["study"]

    response = client.post(
        "/studies",
        json={
            "patient_id": "OWN-F",
            "modality": "cxr",
            "id": a["id"],
            "summary": "a different study",
        },
    )
    assert response.status_code == 400
    assert "another patient" in response.json()["detail"]

    survivors = database.list_studies("OWN-E")
    assert len(survivors) == 1
    assert survivors[0]["id"] == a["id"]
    assert survivors[0]["modality"] == "spirometry"
    assert survivors[0]["summary"] == "the real study"


def test_an_observation_of_another_patient_cannot_be_overwritten(database):
    """The store refuses it.

    The endpoint does not accept an identifier for a measurement at all,
    so the takeover cannot be asked for over HTTP - but the rule lives
    in the store, where every write goes through, and it is checked
    there too.
    """
    database.upsert_patient({"patient_id": "OWN-G"})
    database.upsert_patient({"patient_id": "OWN-H"})

    database.add_observations(
        [
            {
                "patient_id": "OWN-G",
                "code": "20150-9",
                "display": "FEV1",
                "value": 2.5,
                "unit": "L",
                "measured": True,
            }
        ]
    )
    stored = database.list_observations("OWN-G")
    assert len(stored) == 1
    victim_id = stored[0]["id"]

    with pytest.raises(ValueError, match="another patient"):
        database.add_observations(
            [
                {
                    "id": victim_id,
                    "patient_id": "OWN-H",
                    "code": "20150-9",
                    "display": "FEV1",
                    "value": 9.9,
                    "unit": "L",
                    "measured": True,
                }
            ]
        )

    survivors = database.list_observations("OWN-G")
    assert len(survivors) == 1
    assert survivors[0]["value"] == 2.5
    assert database.list_observations("OWN-H") == []


def test_the_measurement_endpoint_does_not_accept_an_identifier(client, database):
    """A measurement cannot be named at all, so it cannot be aimed."""
    database.upsert_patient({"patient_id": "OWN-N"})
    response = client.post(
        "/observations",
        json=[
            {
                "patient_id": "OWN-N",
                "code": "20150-9",
                "value": 2.5,
                "measured": True,
                "id": "a-chosen-identifier",
            }
        ],
    )
    assert response.status_code == 200
    stored = database.list_observations("OWN-N")
    assert len(stored) == 1
    # The identifier the caller sent was not used: the store owns it.
    assert stored[0]["id"] != "a-chosen-identifier"


def test_a_patient_may_still_write_their_own_record_again(client, database):
    """The rule is about *another* patient, not about writing twice."""
    database.upsert_patient({"patient_id": "OWN-I"})

    first = client.post(
        "/patients/OWN-I/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS},
    ).json()["clinical_score"]

    response = client.post(
        "/patients/OWN-I/clinical-scores",
        json={
            "score_id": "curb65",
            "inputs": {**CURB_INPUTS, "confusion": False, "age_ge_65": False},
            "id": first["id"],
        },
    )
    assert response.status_code == 200
    stored = database.list_clinical_scores("OWN-I")
    assert len(stored) == 1
    assert stored[0]["score_value"] == 0
    assert stored[0]["id"] == first["id"]


def test_a_care_plan_of_the_same_patient_is_updated_not_duplicated(client, database):
    database.upsert_patient({"patient_id": "OWN-J"})

    first = client.post(
        "/patients/OWN-J/care-plans",
        json={"intent": "the first version", "author": "dr.j"},
    ).json()["care_plan"]

    response = client.post(
        "/patients/OWN-J/care-plans",
        json={"intent": "the second version", "author": "dr.j", "id": first["id"]},
    )
    assert response.status_code == 200
    stored = database.list_care_plans("OWN-J")
    assert len(stored) == 1
    assert stored[0]["intent"] == "the second version"


def test_the_refusal_is_audited_as_a_refusal_not_as_a_write(client, database):
    """A refused takeover must leave no trace of a write."""
    database.upsert_patient({"patient_id": "OWN-K"})
    database.upsert_patient({"patient_id": "OWN-L"})

    a = client.post(
        "/patients/OWN-K/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS},
    ).json()["clinical_score"]

    before = len(database.list_audit(200))
    response = client.post(
        "/patients/OWN-L/clinical-scores",
        json={"score_id": "curb65", "inputs": CURB_INPUTS, "id": a["id"]},
    )
    assert response.status_code == 400

    # The write was refused, so nothing was written: the audit trail is
    # unchanged and the row still belongs to its own patient.
    assert len(database.list_audit(200)) == before
    row = database.get_clinical_score(a["id"])
    assert row is not None
    assert row["patient_id"] == "OWN-K"
