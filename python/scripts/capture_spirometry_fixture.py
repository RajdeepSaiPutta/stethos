"""Capture the answer of the sidecar for the spirometry record.

The fixture of the contract between the app and the sidecar is a **real**
answer, not a made-up one: this script runs the sidecar through its own
ASGI app and writes what it answered.

    cd python && python3 scripts/capture_spirometry_fixture.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from api.workspace import isolate  # noqa: E402

FIXTURE = REPO_ROOT / "src" / "lib" / "fixtures" / "sidecar_spirometry.json"

RECORD = {
    "modality": "spirometry",
    "input_path": "",
    "data": {"parameters": {"FVC": 2.9, "FEV1": 1.7, "PEF": 8.5}},
}


def main() -> int:
    from fastapi.testclient import TestClient

    # The script asks the sidecar for its answer, and the sidecar only
    # answers a request that carries the token of the session.  It gets
    # a workspace of its own, so that a run of the script never touches
    # the record of the machine it runs on.
    workspace = isolate()

    from api.main import app

    with TestClient(app, headers=workspace.headers) as client:
        response = client.post("/inference", json=RECORD)
    if response.status_code != 200:
        print(f"the sidecar answered {response.status_code}: {response.text[:400]}")
        return 1
    answer = response.json()

    payload = {
        "_comment": (
            "A real answer of the sidecar, captured for the contract between the app and "
            "the sidecar (W2-14). The Python test asserts that the live sidecar answers "
            "with the same keys; the TypeScript test reads this file and runs it through "
            "the code of the app. Nothing in here is made up: it is what the sidecar "
            "answered for the spirometry record below."
        ),
        "_input": RECORD,
        **answer,
    }
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
