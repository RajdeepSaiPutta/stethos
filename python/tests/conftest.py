"""The tests of the sidecar speak to it with the token of the session.

The sidecar refuses a request that does not carry the token, and the
tests drive it through the ASGI interface of Starlette.  Every test
client therefore gets the header, in the same way the shell of the app
and the browser preview of the app get it.

The tests of the guard itself ask for the header explicitly, including
the one that asks for **no** header, so the guard is really exercised
rather than bypassed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

#: The token the tests use.  It is a fixed string and not a secret: it
#: guards a test process that only listens while the test runs.
TEST_TOKEN = "stethos-test-session-token"

os.environ["STETHOS_SESSION_TOKEN"] = TEST_TOKEN

# The sidecar reads the token once and keeps it.  The tests set the
# token before the first import of the module, but a test that changes
# it has to clear the cache.
from api import session as session_module  # noqa: E402

session_module._CACHED_TOKEN = TEST_TOKEN


def _install_test_client_header() -> None:
    """Give every test client the header of the session."""
    from fastapi.testclient import TestClient

    original = TestClient.__init__

    if getattr(TestClient, "_stethos_patched", False):
        return

    def patched(self, *args, **kwargs):
        headers = dict(kwargs.pop("headers", None) or {})
        headers.setdefault(session_module.TOKEN_HEADER, TEST_TOKEN)
        kwargs["headers"] = headers
        original(self, *args, **kwargs)

    patched._stethos_patched = True
    TestClient.__init__ = patched
    TestClient._stethos_patched = True


try:
    _install_test_client_header()
except ImportError:
    # The sidecar's tests that need the client skip themselves when
    # fastapi is not installed.
    pass


@pytest.fixture(autouse=True)
def _the_session_token_is_the_test_token():
    """Every test of this suite speaks with the same token."""
    session_module._CACHED_TOKEN = TEST_TOKEN
    yield
    session_module._CACHED_TOKEN = TEST_TOKEN
