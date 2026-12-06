#!/usr/bin/env python3
"""Validate the FHIR bundle of Stethos with the **official** HAPI validator (W2-06).

    python scripts/validate_fhir.py [--bundle bundle.json] [--jar path/to/validator.jar]

What is validated
-----------------

The bundle is not a hand-written sample: the script runs **every plugin**
on synthetic inputs through the sidecar, asks the sidecar for its FHIR
export and validates the answer. The thing that is checked is the thing
the app ships.

The validator
-------------

The official one from the HAPI FHIR project:

    https://github.com/hapifhir/hapi-fhir/releases

The jar is 351 MB and is **not** in the repository. The script looks for
it in this order:

    1. ``--jar``
    2. ``$STETHOS_HAPI_VALIDATOR_JAR``
    3. ``~/.cache/hapi/hapi-fhir-cli.jar``
    4. ``<repo>/tools/hapi-fhir-cli.jar``

How the result is read
----------------------

The validator reports two kinds of problem.

* **Errors** — ``Issue N: ERROR ...``. The exit code is 1 and the run
  fails. This is the gate.
* **Parse warnings** — ``Unknown element 'x' found while parsing``. The
  R4 model set inside the validator is older than the R4 specification:
  the *official example* of a DiagnosticReport from hl7.org triggers the
  same warning for its ``note`` element, so a warning on its own says
  nothing about our bundle. The script therefore validates that official
  example first and ignores exactly the warnings it produces there. Every
  other unknown element is a defect in our bundle and fails the run — and
  that is how the bare ``Coding`` in ``DiagnosticReport.conclusionCode``
  was found.

Exit codes: 0 = valid, 1 = invalid, 2 = the validator is not available.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
for _path in (str(PYTHON_DIR), str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


#: The official example of a DiagnosticReport from the R4 specification
#: (https://hl7.org/fhir/R4/diagnosticreport-example.html). It is used as
#: the **control**: the warnings it produces are warnings of the tool and
#: not of our bundle.
CONTROL_DIAGNOSTIC_REPORT: Dict[str, Any] = {
    "resourceType": "DiagnosticReport",
    "id": "4321",
    "status": "final",
    "code": {"text": "Chest X-Ray"},
    "subject": {"reference": "Patient/234"},
    "effectiveDateTime": "2013-02-19T10:00:00+00:00",
    "issued": "2013-02-20T10:00:00+00:00",
    "performer": [{"reference": "Practitioner/560"}],
    "result": [{"reference": "Observation/101"}],
    "note": [{"text": "example note"}],
}


UNKNOWN_ELEMENT = re.compile(r"Unknown element '([^']+)' found while parsing")
ISSUE = re.compile(r"Issue \d+: (ERROR|WARNING|INFORMATION)")


def find_validator(explicit: str = "") -> Path | None:
    """Locate the HAPI validator jar."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("STETHOS_HAPI_VALIDATOR_JAR", "")
    if env:
        candidates.append(Path(env))
    candidates.append(Path.home() / ".cache" / "hapi" / "hapi-fhir-cli.jar")
    candidates.append(REPO_ROOT / "tools" / "hapi-fhir-cli.jar")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def run_validator(jar: Path, payload: Dict[str, Any]) -> Tuple[int, str]:
    """Run the validator on one resource and return its exit code and output."""
    process = subprocess.run(
        ["java", "-jar", str(jar), "validate", "-v", "r4", "-d", json.dumps(payload)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    return process.returncode, process.stdout + process.stderr


def unknown_elements(output: str) -> List[str]:
    """The elements the parser did not know, in the order they appeared."""
    return UNKNOWN_ELEMENT.findall(output)


def errors(output: str) -> List[str]:
    """The error lines of the validator output."""
    found = []
    for line in output.splitlines():
        if " ERROR " in line or ISSUE.search(line) and "ERROR" in line:
            found.append(line.strip())
    return found


def build_bundle(skip_slow: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run every plugin through the sidecar and ask it for the FHIR export.

    Returns the bundle and the patient it belongs to.
    """
    from fastapi.testclient import TestClient

    from api.workspace import isolate

    # The script writes patients and exports into the record store, so
    # it gets a store of its own: a run of the script must never touch
    # the record of the machine it runs on.  The workspace has no
    # operator, so the workstation of the script is in the unattended
    # state and the writes are allowed.
    workspace = isolate()

    from api.main import app

    import e2e_offline_test as e2e

    client = TestClient(app, headers=workspace.headers)

    patient = {
        "patient_id": "FHIR-VAL-001",
        "age": 68,
        "sex": "male",
        "height_cm": 172.0,
        "weight_kg": 78.0,
    }

    modality_results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="stethos-fhir-") as tmp:
        tmpdir = Path(tmp)
        ct_path = e2e.synthetic_ct(tmpdir / "volume.npy")
        edf_path = e2e.synthetic_edf(tmpdir / "recording.edf")
        wav_path = e2e.synthetic_wav(tmpdir / "inhaler.wav")
        spiro_path = e2e.synthetic_spirometry(tmpdir / "spirometry.json")
        png_path = REPO_ROOT / "test-data" / "cxr-high-risk.png"
        chest_path = REPO_ROOT / "test-data" / "ct" / "nsclc" / "LUNG1-001-chest.nii.gz"

        runs = [
            ("breath", wav_path, {}),
            ("cxr", str(png_path), {}),
            ("spirometry", spiro_path, {}),
            ("sleep_staging", edf_path, {}),
            ("adherence", wav_path, {}),
            # The models that measure a structure need the size of the
            # voxel.  The synthetic volume is 1 mm isotropic and says so;
            # the quantitative CT model reads the real chest CT that
            # ships with the repository, because the model needs the
            # chest wall around the lung and a phantom does not have
            # one.
            (
                "classical_cv",
                ct_path,
                {"analysis": "nodule", "voxel_size_mm": [1.0, 1.0, 1.0]},
            ),
            (
                "prognostication",
                ct_path,
                {
                    "age": 68,
                    "gender": "male",
                    "stage": "III",
                    "voxel_size_mm": [1.0, 1.0, 1.0],
                },
            ),
        ]
        if not skip_slow:
            runs.append(("ct_emphysema", ct_path, {}))
            runs.append(("ct_quant", str(chest_path), {}))

        for modality, path, options in runs:
            if not Path(path).exists():
                print(f"  ..    {modality}: skipped, no input file")
                continue
            response = client.post(
                "/inference",
                json={
                    "modality": modality,
                    "input_path": path,
                    "options": options,
                    "patient_id": patient["patient_id"],
                },
            )
            if response.status_code != 200:
                print(f"  FAIL  {modality}: HTTP {response.status_code}")
                continue
            result = response.json()
            if result.get("success"):
                modality_results[modality] = result
                print(f"  ok    {modality}: the inference ran")
            else:
                print(f"  FAIL  {modality}: {result.get('error')}")

    export = client.post(
        "/export/fhir",
        json={
            "patient_id": patient["patient_id"],
            "modality_results": modality_results,
            "patient_context": patient,
            # The care plan of the clinician. It is in the bundle that is
            # validated, because a resource that only exists in a test is
            # a resource nobody validated.
            "care_plan": {
                "intent": (
                    "Continue the current inhaled therapy and repeat the "
                    "spirometry in six weeks."
                ),
                "title": "Follow-up plan",
                "author": "Dr A. Clinician",
                "status": "active",
            },
        },
    )
    if export.status_code != 200:
        raise RuntimeError(f"/export/fhir returned {export.status_code}: {export.text[:400]}")
    payload = export.json()
    return payload["bundle"], patient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="", help="validate this bundle instead of building one")
    parser.add_argument("--jar", default="", help="the HAPI validator jar")
    parser.add_argument("--skip-slow", action="store_true", help="skip the whole-volume CT inference")
    parser.add_argument("--out", default="", help="write the validated bundle here")
    args = parser.parse_args()

    jar = find_validator(args.jar)
    if jar is None:
        print("The HAPI FHIR validator was not found.")
        print("Download it with:")
        print("  mkdir -p ~/.cache/hapi && cd ~/.cache/hapi")
        print("  curl -sSLO https://github.com/hapifhir/hapi-fhir/releases/download/v9.0.0/hapi-fhir-9.0.0-cli.zip")
        print("  unzip -o hapi-fhir-9.0.0-cli.zip")
        return 2

    print(f"Stethos — FHIR validation with the official HAPI validator")
    print("=" * 66)
    print(f"  validator: {jar}")

    # -- the control ---------------------------------------------------------
    control_code, control_output = run_validator(jar, CONTROL_DIAGNOSTIC_REPORT)
    control_warnings = set(unknown_elements(control_output))
    if control_code != 0:
        print(f"  FAIL  the official R4 example does not validate either (exit {control_code})")
        print(control_output[-2000:])
        return 1
    print(
        f"  ok    the control (the official R4 DiagnosticReport example) validates"
        f" — the tool itself reports {sorted(control_warnings) or 'no'} as unknown"
    )

    # -- the bundle ----------------------------------------------------------
    if args.bundle:
        bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
        bundle = bundle.get("bundle", bundle)
    else:
        bundle, _patient = build_bundle(skip_slow=args.skip_slow)

    if args.out:
        Path(args.out).write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        print(f"  ok    the bundle was written to {args.out}")

    entries = bundle.get("entry", [])
    print(f"  ..    the bundle holds {len(entries)} resources")

    code, output = run_validator(jar, bundle)
    problems = errors(output)
    unexpected = sorted(set(unknown_elements(output)) - control_warnings)

    if code != 0 or problems or unexpected:
        print("  FAIL  the bundle is not valid FHIR R4")
        for line in problems[:20]:
            print(f"        {line}")
        for element in unexpected:
            print(f"        the parser does not know the element '{element}'")
        print(output[-4000:])
        return 1

    print("  ok    the bundle is valid FHIR R4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
