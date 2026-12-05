"""The sidecar keeps the loopback to itself.

The sidecar listens on the loopback.  Every program on the machine can
reach that port, and a page on the internet may send a request to
``http://127.0.0.1:8765`` and the browser will not stop it.  A sidecar
that answers such a request hands the page the patient record of the
machine.

Two things stand in the way: the **token** of the session, which every
request has to carry, and the **origin**, which tells the sidecar
whether the request came from the app or from a page.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from api import session as session_module  # noqa: E402
from api.main import ALLOWED_ORIGINS, app  # noqa: E402

TOKEN = session_module.load_token()
HEADER = session_module.TOKEN_HEADER


def _client(**kwargs):
    from fastapi.testclient import TestClient

    return TestClient(app, **kwargs)


def test_a_request_without_the_token_is_refused():
    with _client(headers={HEADER: ""}) as client:
        response = client.get("/health")
    assert response.status_code == 403
    assert "session token" in response.json()["detail"]


def test_a_request_with_the_wrong_token_is_refused():
    with _client(headers={HEADER: "not-the-token-of-this-session"}) as client:
        response = client.get("/health")
    assert response.status_code == 403


def test_a_request_with_the_token_is_answered():
    with _client(headers={HEADER: TOKEN}) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_a_page_on_the_internet_is_refused():
    with _client(headers={HEADER: TOKEN}) as client:
        response = client.get(
            "/health", headers={"Origin": "https://example.com"}
        )
    assert response.status_code == 403
    assert "not part of the app" in response.json()["detail"]


def test_the_origins_of_the_app_are_answered():
    with _client(headers={HEADER: TOKEN}) as client:
        for origin in ALLOWED_ORIGINS:
            response = client.get("/health", headers={"Origin": origin})
            assert response.status_code == 200, f"{origin} was refused"


def test_the_preflight_of_the_browser_is_answered():
    """The preflight carries no credentials, so it may not be refused."""
    with _client(headers={HEADER: ""}) as client:
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:1420",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": HEADER,
            },
        )
    assert response.status_code != 403


def test_the_patient_record_is_not_handed_to_a_page():
    """The guard stands in front of every route, not only in front of some."""
    with _client(headers={HEADER: ""}) as client:
        for path in ("/patients", "/models", "/evidence", "/scores"):
            response = client.get(path)
            assert response.status_code == 403, f"{path} was open"


def test_the_token_file_is_readable_by_its_owner_only(tmp_path, monkeypatch):
    monkeypatch.setenv(session_module.TOKEN_FILE_ENV, str(tmp_path / "session-token"))
    monkeypatch.delenv(session_module.TOKEN_ENV, raising=False)
    monkeypatch.setattr(session_module, "_CACHED_TOKEN", None)

    token = session_module.load_token()
    assert token
    path = tmp_path / "session-token"
    assert path.read_text(encoding="utf-8").strip() == token
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600, f"the file of the token is {oct(mode)}"


def test_the_token_is_the_same_the_second_time(tmp_path, monkeypatch):
    monkeypatch.setenv(session_module.TOKEN_FILE_ENV, str(tmp_path / "session-token"))
    monkeypatch.delenv(session_module.TOKEN_ENV, raising=False)
    monkeypatch.setattr(session_module, "_CACHED_TOKEN", None)

    first = session_module.load_token()
    monkeypatch.setattr(session_module, "_CACHED_TOKEN", None)
    second = session_module.load_token()
    assert first == second


def test_a_candidate_that_is_empty_is_not_the_token():
    assert not session_module.token_matches("")
    assert not session_module.token_matches(None)
    assert session_module.token_matches(TOKEN)


def test_the_environment_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv(session_module.TOKEN_FILE_ENV, str(tmp_path / "session-token"))
    monkeypatch.setenv(session_module.TOKEN_ENV, "the-token-of-the-environment")
    monkeypatch.setattr(session_module, "_CACHED_TOKEN", None)
    assert session_module.load_token() == "the-token-of-the-environment"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
