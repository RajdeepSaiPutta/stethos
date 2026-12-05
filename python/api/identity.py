"""Who is using this workstation.

An audit trail that says *something happened* and not *who did it* is
of very little use when somebody asks why a record says what it says.
The clinical store therefore carries the identifier of the operator on
every write, and the operator is a named person with a personal
identification number.

The separation
--------------

The credentials live in their own file and not in the clinical store.
Two reasons. A clinical store may be handed to a registrar, exported
to a hospital or copied to a second machine, and the credentials of
the people who used the workstation should not travel with it. And the
credentials have a different life: the clinical record is kept for
years, the credential file is replaced when somebody leaves.

The PIN
-------

The PIN is never written down in the clear. What is stored is a
scrypt hash of the PIN with a random salt, and the salt is stored next
to it. A PIN is a short secret, so the hash is stretched: scrypt with
a memory-hard parameter, which is what makes guessing expensive. The
file of the credentials is readable by its owner only.

The operator session
--------------------

Unlocking the workstation returns a token that the app holds until the
session ends. The token is a signed statement of *who* unlocked it and
*when it expires*, and it is signed with a secret of the workstation
rather than stored on a server: there is no server here to revoke
anything. The signature is an HMAC, so a token that was not issued by
this workstation does not verify, and an expired token does not verify
even though its signature is good.

A workstation that has **no operator yet** is not locked. The app says
so, and the health answer says so, and the trail records that no
operator was present. A workstation that has an operator is locked:
every write of patient data needs a valid operator session.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import stat
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

__all__ = [
    "OPERATOR_HEADER",
    "OPERATOR_FILE_NAME",
    "Operator",
    "IdentityStore",
    "operator_token",
    "verify_operator_token",
    "current_operator",
    "set_current_operator",
]


#: The header that carries the operator session.
OPERATOR_HEADER = "x-stethos-operator"

#: The name of the file of the credentials, next to the clinical store.
OPERATOR_FILE_NAME = "operators.json"

#: How long an unlocked workstation stays unlocked, in seconds.
DEFAULT_SESSION_SECONDS = 8 * 60 * 60

#: The memory-hard parameter of the hash of the PIN.
_SCRYPT_N = 2 ** 15
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32

#: The memory the hash may use.  The default of OpenSSL is 32 MiB,
#: which is exactly what this parameter needs, and a hash that sits on
#: the limit is a hash that fails on another machine.  The ceiling is
#: stated here so that the hash is the same everywhere.
_SCRYPT_MAXMEM = 64 * 1024 * 1024

#: The minimum length of a PIN.  A shorter one is a guessable one.
_MINIMUM_PIN_LENGTH = 6


@dataclass(frozen=True)
class Operator:
    """One person who may use the workstation."""

    id: str
    display_name: str
    role: str
    active: bool = True
    created_at: str = ""
    last_seen: str = ""

    def as_dict(self) -> Dict[str, object]:
        """The operator as the API reads it.  It carries no secret."""
        return asdict(self)


def _scrypt(password: str, salt: bytes) -> bytes:
    """The hash of a PIN."""
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


class IdentityStore:
    """The operators of one workstation."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = __import__("threading").Lock()

    # -- the file -----------------------------------------------------------

    def _read(self) -> Dict[str, object]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return {"secret": "", "operators": []}
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return {"secret": "", "operators": []}
        if not isinstance(data, dict):
            return {"secret": "", "operators": []}
        data.setdefault("secret", "")
        data.setdefault("operators", [])
        return data

    def _write(self, data: Dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        descriptor = os.open(str(self.path), flags, stat.S_IRUSR | stat.S_IWUSR)
        try:
            os.write(descriptor, json.dumps(data, indent=2, sort_keys=True).encode("utf-8"))
        finally:
            os.close(descriptor)
        try:
            os.chmod(str(self.path), stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass

    # -- the operators ------------------------------------------------------

    def has_operators(self) -> bool:
        """Has anybody locked this workstation?"""
        with self._lock:
            return bool(self._read().get("operators"))

    def list(self) -> List[Operator]:
        """Every operator of the workstation."""
        with self._lock:
            data = self._read()
        return [
            Operator(
                id=str(item.get("id") or ""),
                display_name=str(item.get("display_name") or ""),
                role=str(item.get("role") or ""),
                active=bool(item.get("active", True)),
                created_at=str(item.get("created_at") or ""),
                last_seen=str(item.get("last_seen") or ""),
            )
            for item in data.get("operators", [])
        ]

    def get(self, operator_id: str) -> Optional[Operator]:
        """One operator, or ``None``."""
        for operator in self.list():
            if operator.id == operator_id:
                return operator
        return None

    def create(
        self,
        display_name: str,
        pin: str,
        role: str = "clinician",
        operator_id: Optional[str] = None,
    ) -> Operator:
        """Add an operator.

        The PIN is refused when it is too short, and the name is
        refused when it is empty.  A person who cannot be named in the
        trail is not an operator.
        """
        name = str(display_name or "").strip()
        if not name:
            raise ValueError("an operator needs a name")
        if len(str(pin or "")) < _MINIMUM_PIN_LENGTH:
            raise ValueError(
                f"the identification number has to be at least "
                f"{_MINIMUM_PIN_LENGTH} characters long"
            )

        with self._lock:
            data = self._read()
            operators = list(data.get("operators") or [])
            if not data.get("secret"):
                data["secret"] = _b64(secrets.token_bytes(32))

            identifier = operator_id or _b64(secrets.token_bytes(9))
            if any(str(item.get("id")) == identifier for item in operators):
                raise ValueError("there is already an operator with that identifier")

            salt = secrets.token_bytes(16)
            operator = Operator(
                id=identifier,
                display_name=name,
                role=str(role or "clinician"),
                active=True,
                created_at=_now(),
            )
            operators.append({
                "id": operator.id,
                "display_name": operator.display_name,
                "role": operator.role,
                "active": True,
                "created_at": operator.created_at,
                "last_seen": "",
                "pin_salt": _b64(salt),
                "pin_hash": _b64(_scrypt(str(pin), salt)),
            })
            data["operators"] = operators
            self._write(data)
            return operator

    def verify(self, operator_id: str, pin: str) -> bool:
        """Is this the identification number of this operator?"""

        with self._lock:
            data = self._read()
            for item in data.get("operators") or []:
                if str(item.get("id")) != str(operator_id):
                    continue
                if not item.get("active", True):
                    return False
                try:
                    salt = _unb64(str(item["pin_salt"]))
                    expected = _unb64(str(item["pin_hash"]))
                except (KeyError, ValueError):
                    return False
                given = _scrypt(str(pin or ""), salt)
                return hmac.compare_digest(given, expected)
            return False

    def touch(self, operator_id: str) -> None:
        """Record that this operator was seen."""
        with self._lock:
            data = self._read()
            changed = False
            for item in data.get("operators") or []:
                if str(item.get("id")) == str(operator_id):
                    item["last_seen"] = _now()
                    changed = True
            if changed:
                self._write(data)

    def deactivate(self, operator_id: str) -> bool:
        """Stop an operator from unlocking the workstation."""
        with self._lock:
            data = self._read()
            changed = False
            for item in data.get("operators") or []:
                if str(item.get("id")) == str(operator_id):
                    item["active"] = False
                    changed = True
            if changed:
                self._write(data)
            return changed

    # -- the session --------------------------------------------------------

    def secret(self) -> bytes:
        """The secret of the workstation, made when it is needed."""
        with self._lock:
            data = self._read()
            value = str(data.get("secret") or "")
            if not value:
                data["secret"] = _b64(secrets.token_bytes(32))
                self._write(data)
                value = str(data["secret"])
        return _unb64(value)

    def issue(
        self,
        operator_id: str,
        seconds: int = DEFAULT_SESSION_SECONDS,
    ) -> Dict[str, object]:
        """The token of an unlocked workstation."""
        expires_at = int(time.time()) + int(seconds)
        payload = f"{operator_id}:{expires_at}"
        signature = hmac.new(
            self.secret(), payload.encode("utf-8"), hashlib.sha256
        ).digest()
        return {
            "token": f"{_b64(payload.encode('utf-8'))}.{_b64(signature)}",
            "operator_id": operator_id,
            "expires_at": expires_at,
        }


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def operator_token(operator_id: str, expires_at: int, secret: bytes) -> str:
    """The token of an operator session."""
    payload = f"{operator_id}:{expires_at}"
    signature = hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).digest()
    return f"{_b64(payload.encode('utf-8'))}.{_b64(signature)}"


def verify_operator_token(token: str, secret: bytes) -> Optional[Dict[str, object]]:
    """Who does this token belong to, and is it still good?

    ``None`` when the token is malformed, when the signature does not
    verify, or when it has expired.  A token that does not verify is
    not an operator.
    """
    if not token or "." not in token:
        return None
    encoded, signature = token.split(".", 1)
    try:
        payload = _unb64(encoded).decode("utf-8")
        given = _unb64(signature)
    except (ValueError, UnicodeDecodeError):
        return None
    expected = hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).digest()
    if not hmac.compare_digest(given, expected):
        return None
    if ":" not in payload:
        return None
    operator_id, _, expires = payload.rpartition(":")
    try:
        expires_at = int(expires)
    except ValueError:
        return None
    if expires_at < int(time.time()):
        return None
    return {"operator_id": operator_id, "expires_at": expires_at}


#: The operator of the request that is being handled.
_CURRENT = __import__("contextvars").ContextVar("stethos_operator", default=None)


def current_operator() -> Optional[str]:
    """The identifier of the operator of this request, or ``None``."""
    return _CURRENT.get()


def set_current_operator(operator_id: Optional[str]):
    """Set the operator of this request.  Returns the token to restore."""
    return _CURRENT.set(operator_id)


def reset_current_operator(token) -> None:
    """Put the operator of the request back."""
    try:
        _CURRENT.reset(token)
    except (ValueError, LookupError):
        pass
