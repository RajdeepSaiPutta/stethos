"""A script gets a record store of its own.

The scripts that drive the sidecar through its own ASGI application
write patients, studies, observations and exports into the record
store.  On a developer machine that store is the record of the real
patients of the clinician, and a script that runs by accident must not
touch it.

The workspace is what keeps the script away from it: a temporary
directory, a temporary store, a temporary set of credentials and a token
of the script's own.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from api.workspace import TEST_TOKEN, isolate  # noqa: E402


@pytest.fixture()
def isolated(tmp_path):
    """A workspace of its own, with the environment restored afterwards."""
    from api import session as session_module

    names = (
        session_module.TOKEN_ENV,
        "STETHOS_DB_PATH",
        "STETHOS_OPERATOR_FILE",
    )
    saved = {name: os.environ.get(name) for name in names}
    session_module._CACHED_TOKEN = None
    try:
        yield isolate(tmp_path / "workspace")
    finally:
        session_module._CACHED_TOKEN = None
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_the_workspace_points_the_store_somewhere_else(isolated):
    assert os.environ["STETHOS_DB_PATH"] == str(isolated.directory / "stethos.db")
    assert os.environ["STETHOS_OPERATOR_FILE"] == str(
        isolated.directory / "operators.json"
    )


def test_the_workspace_carries_the_token_of_the_session(isolated):
    from api.session import TOKEN_HEADER, load_token, token_matches

    assert isolated.headers == {TOKEN_HEADER: TEST_TOKEN}
    assert load_token() == TEST_TOKEN
    assert token_matches(isolated.headers[TOKEN_HEADER]) is True
    assert token_matches("some other token") is False


def test_the_sidecar_answers_a_request_that_carries_the_token(isolated):
    from fastapi.testclient import TestClient

    from api import main
    from api.database import set_database

    set_database(None)
    try:
        client = TestClient(main.app, headers=isolated.headers)
        answer = client.get("/health")
        assert answer.status_code == 200
    finally:
        set_database(None)


def test_the_record_of_the_script_is_written_into_the_workspace(isolated):
    from fastapi.testclient import TestClient

    from api import main
    from api.database import set_database

    set_database(None)
    try:
        client = TestClient(main.app, headers=isolated.headers)
        answer = client.post("/patients", json={"patient_id": "P-SCRIPT-1", "age": 68})
        assert answer.status_code == 200
    finally:
        set_database(None)

    assert (isolated.directory / "stethos.db").exists()
    assert not (REPO_ROOT / "stethos.db").exists()


def test_the_workspace_has_no_operator_and_it_is_unattended(isolated):
    from api.operators import identity_store

    assert identity_store().has_operators() is False


def test_the_workspace_removes_itself(isolated):
    directory = isolated.directory
    assert directory.exists()
    isolated.cleanup()
    assert not directory.exists()
