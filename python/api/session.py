"""The session token of the sidecar.

The sidecar listens on the loopback.  A loopback port is reachable by
every program on the machine and by every page of every browser the
clinician has open, and a browser page on the internet may well send a
request to ``http://127.0.0.1:8765``.  A sidecar that answers such a
request hands the page the patient record of the machine.

The answer is a **session token**: a random secret that the shell of the
app and the sidecar share and that every request has to carry.  A page
in a browser cannot read the token, because the token lives in a file
that only the user can read, and the sidecar refuses the request that
does not carry it.

The token file lives in the application data directory of the app, with
the permissions of its owner only, and it is the single source of truth
for both sides:

* the Rust shell reads it, or makes one when it is not there yet, and
  passes it to the sidecar it starts;
* the sidecar reads it when it was not given one in the environment;
* the browser preview of the app reads it through the dev server, which
  is the one case in which the front end has to speak to the sidecar
  directly.

The token is **not** a password and it is not a login: it binds a local
HTTP port to the process that owns it.  It does not replace the
operating-system account, the file permissions of the data directory or
the audit trail.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
import sys
from pathlib import Path
from typing import Optional

__all__ = [
    "TOKEN_HEADER",
    "TOKEN_ENV",
    "TOKEN_FILE_ENV",
    "APP_IDENTIFIER",
    "token_file",
    "load_token",
    "token_matches",
    "rotate_token",
]


#: The header every request has to carry.
TOKEN_HEADER = "x-stethos-session"

#: The environment variable the shell uses to hand the token over.
TOKEN_ENV = "STETHOS_SESSION_TOKEN"

#: The environment variable that names the file of the token.
TOKEN_FILE_ENV = "STETHOS_SESSION_TOKEN_FILE"

#: The identifier of the app, the same one the Tauri configuration uses.
#: The data directory of the app is named after it, so both sides of the
#: handshake find the same file.
APP_IDENTIFIER = "com.rajdeepputta.stethos"

#: The bytes of randomness in a token.
_TOKEN_BYTES = 32


def default_token_file() -> Path:
    """Where the token lives when nothing else says otherwise.

    The path mirrors the ``app_data_dir`` of the Tauri shell, so that
    the shell and the sidecar agree on the file without having to be
    told about it.
    """
    override = os.environ.get(TOKEN_FILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()

    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share"))
    return base / APP_IDENTIFIER / "session-token"


def token_file() -> Path:
    """The file of the token."""
    return default_token_file()


def _write_token(path: Path, token: str) -> None:
    """Write the token so that only its owner can read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the file with the permissions of the owner only, before the
    # secret is in it: a file that is briefly world-readable is a file
    # somebody else may read.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    descriptor = os.open(str(path), flags, stat.S_IRUSR | stat.S_IWUSR)
    try:
        os.write(descriptor, token.encode("utf-8"))
    finally:
        os.close(descriptor)
    _restrict_permissions(path)


def _create_token(path: Path, token: str) -> bool:
    """Create the file of the token, if nobody else made it first.

    The create is exclusive on purpose.  The shell of the app, the
    sidecar and the dev server may all find the file missing at the
    same moment, and the one that loses the race has to read the token
    of the one that won it.  Two tokens in two places would break every
    request.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(str(path), flags, stat.S_IRUSR | stat.S_IWUSR)
    except FileExistsError:
        return False
    try:
        os.write(descriptor, token.encode("utf-8"))
    finally:
        os.close(descriptor)
    _restrict_permissions(path)
    return True


def _restrict_permissions(path: Path) -> None:
    """Keep the file of the token to its owner."""
    try:
        os.chmod(str(path), stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        # A file system that does not know about the permissions is a
        # warning, not a reason to refuse to start.
        pass


def _read_token(path: Path) -> Optional[str]:
    """The token in the file, or None when there is none."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text or None


#: The token of this process, read once.
#:
#: The token does not change while the sidecar runs: the shell and the
#: sidecar have to agree on it for the whole life of the process, and
#: a file that is read on every request would turn a missing file into
#: a new token on every request.
_CACHED_TOKEN: Optional[str] = None


def rotate_token(path: Optional[Path] = None) -> str:
    """Make a new token and put it in the file.

    A new token is made when the shell of the app starts and the file
    is not there yet, so that the secret of a session that has ended
    does not stay valid for the next one.  The sidecar that is already
    running keeps the token it has, and the shell reads it from the
    same file.
    """
    target = path or token_file()
    token = secrets.token_urlsafe(_TOKEN_BYTES)
    _write_token(target, token)
    return token


def load_token() -> str:
    """The token of this sidecar.

    The environment wins, because the shell that started the sidecar
    knows the token it handed over.  Then the file, because the shell
    and the sidecar have to agree on it.  Then a new one, for the case
    where the sidecar was started by hand.
    """
    global _CACHED_TOKEN
    if _CACHED_TOKEN:
        return _CACHED_TOKEN

    from_environment = os.environ.get(TOKEN_ENV, "").strip()
    if from_environment:
        _CACHED_TOKEN = from_environment
        return _CACHED_TOKEN

    path = token_file()
    existing = _read_token(path)
    if existing:
        _CACHED_TOKEN = existing
        return existing

    token = secrets.token_urlsafe(_TOKEN_BYTES)
    for _ in range(3):
        try:
            if _create_token(path, token):
                _CACHED_TOKEN = token
                return token
        except OSError:
            pass
        # Somebody else made the file first: read what they wrote.
        existing = _read_token(path)
        if existing:
            _CACHED_TOKEN = existing
            return existing

    # The file exists but holds nothing readable.  Overwrite it rather
    # than run without a secret.
    _write_token(path, token)
    _CACHED_TOKEN = token
    return token


def token_matches(candidate: Optional[str]) -> bool:
    """Whether a candidate is the token of this sidecar.

    The comparison is in constant time, so that the time the answer
    takes does not tell a guesser how much of the token it got right.
    """
    if not candidate:
        return False
    expected = load_token()
    return secrets.compare_digest(candidate, expected)


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------


class SessionGuard:
    """The middleware that keeps the loopback private.

    Two checks, in this order:

    * the **origin**.  A page on the internet may send a request to
      ``http://127.0.0.1:8765`` and the browser will not stop it, so a
      request that carries an origin the app does not use is refused
      outright.  A request without an origin comes from a program and
      not from a page, and it is judged by the token alone.
    * the **token**.  Every request has to carry the secret of the
      session.

    The preflight request of the browser is let through: it carries no
    credentials, it only asks which headers are allowed, and the CORS
    middleware answers it.
    """

    def __init__(self, app, allowed_origins) -> None:
        self.app = app
        self.allowed_origins = set(allowed_origins)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }

        origin = headers.get("origin")
        if origin and origin not in self.allowed_origins:
            await _refuse(
                send,
                "This request comes from a page that is not part of the "
                f"app (origin {origin}). The sidecar answers the app and "
                "nothing else.",
            )
            return

        if scope.get("method", "GET").upper() == "OPTIONS":
            await self.app(scope, receive, send)
            return

        if not token_matches(headers.get(TOKEN_HEADER)):
            await _refuse(
                send,
                "The request carries no session token, so it did not come "
                "from the app. Restart the app: the token of the session "
                "may have changed.",
            )
            return

        await self.app(scope, receive, send)


async def _refuse(send, message: str) -> None:
    """Answer with a refusal that says why."""
    body = json.dumps({"detail": message}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
