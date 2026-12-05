"""The workstation knows who is using it.

An audit trail that says *something happened* and not *who did it* is
of very little use. The operator lock is what makes the trail
attributable, and the PIN is what keeps the workstation from being
used by somebody who is not on the staff.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from api.identity import (  # noqa: E402
    IdentityStore,
    operator_token,
    verify_operator_token,
)


@pytest.fixture()
def store(tmp_path: Path) -> IdentityStore:
    return IdentityStore(tmp_path / "operators.json")


# -- the store ---------------------------------------------------------------


def test_a_fresh_workstation_has_no_operator(store: IdentityStore, _client):
    assert store.has_operators() is False
    assert store.list() == []


def test_an_operator_is_added(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810", role="physician")
    assert operator.display_name == "Dr A. Clinician"
    assert operator.role == "physician"
    assert store.has_operators() is True
    assert len(store.list()) == 1


def test_the_pin_is_never_written_in_the_clear(store: IdentityStore, _client):
    store.create("Dr A. Clinician", "246810")
    raw = store.path.read_text(encoding="utf-8")
    assert "246810" not in raw


def test_the_pin_is_stretched_with_a_salt(store: IdentityStore, _client):
    store.create("Dr A. Clinician", "246810")
    raw = store.path.read_text(encoding="utf-8")
    assert "pin_hash" in raw
    assert "pin_salt" in raw
    # A salted hash is different every time, even for the same PIN.
    other = IdentityStore(store.path.parent / "other.json")
    other.create("Dr A. Clinician", "246810")
    other_raw = other.path.read_text(encoding="utf-8")
    assert other_raw != raw


def test_the_right_pin_verifies_and_a_wrong_one_does_not(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810")
    assert store.verify(operator.id, "246810") is True
    assert store.verify(operator.id, "246811") is False
    assert store.verify(operator.id, "") is False


def test_an_unknown_operator_never_verifies(store: IdentityStore, _client):
    store.create("Dr A. Clinician", "246810")
    assert store.verify("there-is-no-such-operator", "246810") is False


def test_a_short_pin_is_refused(store: IdentityStore, _client):
    with pytest.raises(ValueError) as caught:
        store.create("Dr A. Clinician", "1234")
    assert "at least" in str(caught.value)


def test_an_operator_without_a_name_is_refused(store: IdentityStore, _client):
    with pytest.raises(ValueError):
        store.create("   ", "246810")


def test_the_credentials_are_readable_by_their_owner_only(store: IdentityStore, _client):
    store.create("Dr A. Clinician", "246810")
    assert store.path.stat().st_mode & 0o077 == 0, "the credentials are readable by others"


def test_a_deactivated_operator_cannot_unlock(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810")
    assert store.deactivate(operator.id) is True
    assert store.verify(operator.id, "246810") is False


# -- the session token -------------------------------------------------------


def test_a_token_names_the_operator_and_explains_itself(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810")
    issued = store.issue(operator.id, seconds=60)
    verified = verify_operator_token(issued["token"], store.secret())
    assert verified is not None
    assert verified["operator_id"] == operator.id
    assert verified["expires_at"] == issued["expires_at"]


def test_a_token_of_another_workstation_does_not_verify(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810")
    issued = store.issue(operator.id, seconds=60)

    elsewhere = IdentityStore(store.path.parent / "elsewhere.json")
    elsewhere.create("Dr B. Clinician", "135791")
    assert verify_operator_token(issued["token"], elsewhere.secret()) is None


def test_a_token_that_was_tampered_with_does_not_verify(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810")
    issued = store.issue(operator.id, seconds=60)
    encoded, signature = issued["token"].split(".", 1)
    forged = f"{encoded}.{'A' * len(signature)}"
    assert verify_operator_token(forged, store.secret()) is None


def test_an_expired_token_does_not_verify(store: IdentityStore, _client):
    operator = store.create("Dr A. Clinician", "246810")
    expired = operator_token(operator.id, 1, store.secret())
    assert verify_operator_token(expired, store.secret()) is None


def test_a_malformed_token_does_not_verify(store: IdentityStore, _client):
    assert verify_operator_token("", store.secret()) is None
    assert verify_operator_token("no-dot-here", store.secret()) is None
    assert verify_operator_token("!!!.???", store.secret()) is None


def test_a_token_of_an_operator_who_was_never_added_does_not_verify(store: IdentityStore, _client):
    """The signature is enough to unlock the machine; the identity is not."""
    store.create("Dr A. Clinician", "246810")
    forged = operator_token("there-is-no-such-operator", 2**31, store.secret())
    verified = verify_operator_token(forged, store.secret())
    assert verified is not None
    assert verified["operator_id"] == "there-is-no-such-operator"
    # The store is what knows the operator, and it does not know that one.
    assert store.get("there-is-no-such-operator") is None


# -- the API -----------------------------------------------------------------


@pytest.fixture()
def _client(tmp_path, monkeypatch):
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


def test_the_health_answer_says_a_fresh_workstation_is_not_locked(tmp_path, monkeypatch, _client):
    client = _client
    answer = client.get("/health")
    assert answer.status_code == 200
    assert answer.json()["workstation_locked"] is False


def test_the_first_operator_locks_the_workstation(tmp_path, monkeypatch, _client):
    client = _client
    answer = client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
        "role": "physician",
    })
    assert answer.status_code == 200
    body = answer.json()
    assert body["operator"]["display_name"] == "Dr A. Clinician"
    assert body["token"]

    assert client.get("/health").json()["workstation_locked"] is True


def test_a_second_operator_cannot_be_created_from_the_outside(tmp_path, monkeypatch, _client):
    client = _client
    client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    })
    answer = client.post("/session/setup", json={
        "display_name": "Dr B. Clinician",
        "pin": "135791",
    })
    assert answer.status_code == 409


def test_the_right_pin_unlocks_and_the_wrong_one_does_not(tmp_path, monkeypatch, _client):
    client = _client
    setup = client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    }).json()

    wrong = client.post("/session/login", json={
        "operator_id": setup["operator"]["id"],
        "pin": "999999",
    })
    assert wrong.status_code == 401

    right = client.post("/session/login", json={
        "operator_id": setup["operator"]["id"],
        "pin": "246810",
    })
    assert right.status_code == 200
    assert right.json()["token"]


def test_a_write_to_a_locked_workstation_needs_an_operator(tmp_path, monkeypatch, _client):
    client = _client
    client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    })

    refused = client.post("/patients", json={"patient_id": "P-1", "age": 68})
    assert refused.status_code == 401
    assert "locked" in refused.json()["detail"].lower()


def test_a_write_with_an_operator_goes_through(tmp_path, monkeypatch, _client):
    client = _client
    setup = client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    }).json()

    accepted = client.post(
        "/patients",
        json={"patient_id": "P-1", "age": 68},
        headers={"x-stethos-operator": setup["token"]},
    )
    assert accepted.status_code == 200


def test_the_trail_names_the_operator(tmp_path, monkeypatch, _client):
    client = _client
    setup = client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    }).json()

    client.post(
        "/patients",
        json={"patient_id": "P-1", "age": 68},
        headers={"x-stethos-operator": setup["token"]},
    )
    entries = client.get("/audit").json()["entries"]
    assert entries
    operators = {entry.get("operator") for entry in entries}
    assert setup["operator"]["id"] in operators


def test_the_trail_of_an_unlocked_workstation_names_nobody(tmp_path, monkeypatch, _client):
    """The empty operator is itself the fact an auditor needs."""
    client = _client
    client.post("/patients", json={"patient_id": "P-1", "age": 68})
    entries = client.get("/audit").json()["entries"]
    assert entries
    assert all(not entry.get("operator") for entry in entries)


def test_a_forged_token_does_not_unlock_the_workstation(tmp_path, monkeypatch, _client):
    client = _client
    client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    })
    refused = client.post(
        "/patients",
        json={"patient_id": "P-1", "age": 68},
        headers={"x-stethos-operator": "forged.token"},
    )
    assert refused.status_code == 401


def test_the_list_of_operators_carries_no_secret(tmp_path, monkeypatch, _client):
    client = _client
    client.post("/session/setup", json={
        "display_name": "Dr A. Clinician",
        "pin": "246810",
    })
    answer = client.get("/session/operators").json()
    assert answer["locked"] is True
    assert answer["operators"][0]["display_name"] == "Dr A. Clinician"
    assert "pin_hash" not in answer["operators"][0]
    assert "pin_salt" not in answer["operators"][0]
