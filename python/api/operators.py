"""The second lock: who is using this workstation.

The session token of the app binds the local port to the process that
owns it.  It says nothing about the person at the keyboard, and a
trail that does not name the person is a trail that cannot answer a
question.

The operator guard reads the token of the unlocked workstation from the
``x-stethos-operator`` header and puts the person it belongs to in the
context of the request.  Every write of patient data then carries that
person into the audit trail.

A workstation that has **never been locked** has no operator, and the
guard lets the request through: the app has to be usable before it has
been set up, and a fresh installation that refuses everything is not a
workstation.  The health answer says that the workstation is not
locked, so the fact is visible rather than implied.

A workstation that **has** an operator is locked.  A write without a
valid operator token is refused with 401, and the refusal says what
is missing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from api.identity import (
    OPERATOR_FILE_NAME,
    IdentityStore,
    reset_current_operator,
    set_current_operator,
    verify_operator_token,
)

__all__ = [
    "OperatorGuard",
    "identity_store",
    "operator_store_path",
    "require_operator",
]


def operator_store_path() -> Path:
    """Where the credentials of the workstation live."""
    override = os.environ.get("STETHOS_OPERATOR_FILE", "").strip()
    if override:
        return Path(override)
    from api.database import default_database_path

    return Path(default_database_path()).parent / OPERATOR_FILE_NAME


def identity_store() -> IdentityStore:
    """The store of the operators of this workstation."""
    return IdentityStore(operator_store_path())


class OperatorGuard:
    """Put the operator of the request in the context.

    The guard never refuses a request on its own.  It reads the token,
    and when the token is good the person it names is in the context
    for the audit trail to use.  A workstation that has an operator is
    locked by ``require_operator``, which the mutating endpoints call.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        """The pure ASGI form of the guard.

        The middleware is written against the ASGI interface rather
        than against a framework class, so that the sidecar imports
        nothing that its requirements do not name.
        """
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers") or []
        }
        token = headers.get("x-stethos-operator", "")
        operator_id: Optional[str] = None
        expires_at: Optional[int] = None

        store = identity_store()
        if token and store.has_operators():
            verified = verify_operator_token(token, store.secret())
            if verified:
                operator_id = str(verified["operator_id"])
                expires_at = int(verified["expires_at"])
                store.touch(operator_id)

        scope.setdefault("state", {})
        scope["state"]["operator_id"] = operator_id
        scope["state"]["operator_expires_at"] = expires_at

        context_token = set_current_operator(operator_id)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_current_operator(context_token)


def require_operator(request: Request) -> Optional[str]:
    """The operator of a write, or a refusal.

    ``None`` is returned when the workstation has no operator yet: the
    app is usable before it has been set up, and the trail records that
    nobody was present.  When the workstation **has** an operator, a
    write without a valid operator token is refused with 401.
    """
    store = identity_store()
    if not store.has_operators():
        return None

    operator_id = getattr(request.state, "operator_id", None)
    if operator_id:
        return str(operator_id)

    raise HTTPException(
        status_code=401,
        detail=(
            "This workstation is locked and the request carries no operator. "
            "Unlock the workstation before writing to the record of a patient."
        ),
    )
