"""A throwaway workspace for the standalone scripts.

The scripts that drive the sidecar through its own ASGI application —
the end-to-end test, the FHIR validation and the capture of the
spirometry fixture — write patients, studies, observations and exports
into the record store.  On a developer machine that store is the record
of the real patients of the clinician, and a script that runs by
accident, or that a CI job runs on a machine that happens to hold a
store, must not touch it.

The helper points the sidecar at a temporary directory and gives it a
token of its own.  Three things follow from it:

* the record store of the script is a new file in a new directory, so
  no patient of the machine is read and no patient of the machine is
  changed;
* the credentials of the operators are a new file in the same
  directory, so the workstation of the script has **no operator** and
  the script runs in the *unattended* state: the writes are allowed and
  the trail records an empty operator.  This is the honest state of a
  fresh workstation, and it is the state the scripts were written for;
* the session token is one the script knows, so the sidecar of the
  script answers the requests of the script and nothing else.

The helper has to run **before the first request**, not before the
import: the sidecar reads the token when it is asked for the first
time, and it builds the record store when it is first used.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

from api.session import TOKEN_ENV, TOKEN_HEADER

__all__ = [
    "Workspace",
    "isolate",
    "TEST_TOKEN",
    "TOKEN_ENV",
    "TOKEN_HEADER",
]


#: The token the isolated sidecar uses.
#:
#: It is a fixed string and not a secret: the sidecar of the script
#: listens to the script and to nothing else, and the directory it
#: lives in is removed when the script is done.
TEST_TOKEN = "stethos-script-session-token"

#: The environment variable that names the record store of the script.
DB_ENV = "STETHOS_DB_PATH"

#: The environment variable that names the credentials of the operators.
OPERATOR_ENV = "STETHOS_OPERATOR_FILE"


class Workspace:
    """A temporary record store and the token that opens it."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @property
    def headers(self) -> Dict[str, str]:
        """The headers every request of the script has to carry."""
        return {TOKEN_HEADER: TEST_TOKEN}

    def cleanup(self) -> None:
        """Remove the workspace and everything in it."""
        shutil.rmtree(self.directory, ignore_errors=True)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *_exc) -> None:
        self.cleanup()


def isolate(directory: Optional[Path | str] = None) -> Workspace:
    """Point the sidecar at a temporary record store and give it a token.

    The directory is made when it is not given.  The caller owns it and
    should remove it when it is done; a :class:`Workspace` used as a
    context manager removes itself.
    """
    if directory is None:
        directory = tempfile.mkdtemp(prefix="stethos-script-")
    base = Path(directory).expanduser()
    base.mkdir(parents=True, exist_ok=True)

    os.environ[TOKEN_ENV] = TEST_TOKEN
    os.environ[DB_ENV] = str(base / "stethos.db")
    os.environ[OPERATOR_ENV] = str(base / "operators.json")

    workspace = Workspace(base)
    # The workspace is removed when the process ends, whatever the
    # script did or did not finish: a script that fails halfway must
    # not leave a record store behind.
    atexit.register(workspace.cleanup)
    return workspace
