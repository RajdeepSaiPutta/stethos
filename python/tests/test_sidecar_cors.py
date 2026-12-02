"""Tests for the sidecar's HTTP surface.

The sidecar is a **local** server: it listens on the loopback and it
answers the browser preview of the app, which is a vite dev server.
The browser sends the origin it used, and the CORS policy has to list
every name the dev server can be reached by - ``localhost``,
``127.0.0.1`` and ``[::1]`` are three different origins to a browser,
and one of them was missing, so the preview worked on one address and
was refused on another.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from api.main import ALLOWED_ORIGINS, app  # noqa: E402


def _cors_headers(origin: str) -> dict:
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        response = client.get("/health", headers={"Origin": origin})
    return dict(response.headers)


def test_the_loopback_is_allowed_under_every_name():
    """``localhost``, ``127.0.0.1`` and ``[::1]`` are three origins."""
    for host in ("localhost", "127.0.0.1", "[::1]"):
        origin = f"http://{host}:1420"
        assert origin in ALLOWED_ORIGINS, f"{origin} is not allowed"


def test_the_browser_preview_is_not_refused_by_the_cors_policy():
    """The dev server of the preview answers on every loopback name."""
    for host in ("localhost", "127.0.0.1", "[::1]"):
        origin = f"http://{host}:1420"
        headers = _cors_headers(origin)
        assert headers.get("access-control-allow-origin") == origin, (
            f"the sidecar refused {origin}: {headers}"
        )


def test_the_sidecar_reports_which_version_answered():
    """A health answer that does not name the version cannot be checked."""
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body.get("version"), "the health answer does not say which version is running"
    assert body["version"] == app.version


def test_the_tauri_origins_are_allowed():
    for origin in ("tauri://localhost", "http://tauri.localhost"):
        assert origin in ALLOWED_ORIGINS


def test_a_foreign_origin_is_not_allowed():
    """The sidecar is local; a page on the internet may not reach it."""
    headers = _cors_headers("https://example.com")
    assert "access-control-allow-origin" not in headers


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
