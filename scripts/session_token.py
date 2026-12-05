#!/usr/bin/env python3
"""Print the session token of the app.

The launcher of the app needs the token to ask the sidecar whether it
is alive: the sidecar refuses a request that does not carry it, and
that is the point of it.  The token lives in a file in the data
directory of the app, and this script makes the file when it is not
there yet, with the same exclusive create the sidecar and the shell of
the app use.

    python scripts/session_token.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from api.session import load_token  # noqa: E402


def main() -> int:
    print(load_token())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
