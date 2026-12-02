"""Do the new parity tests actually catch the two defects of W11?

The project does not accept a test that passes on the broken code: the
proof that a test holds a fix is that it **fails** when the fix is
undone. This script undoes the two defects one at a time and reports
whether the gate notices.

    python3 scripts/mutation_check_prognostication.py

It is not part of the test suite: it changes files on purpose, so it
runs on demand and restores what it touched.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
METADATA = PYTHON_ROOT / "models" / "prognostication_v1.json"

#: The transform as it was before the fix: indexing a table with one
#: integer takes a **row**, so the row whose index happens to be a
#: transformed feature was compressed in full and the others were not
#: compressed at all.
BROKEN_TRANSFORM = '''
import numpy as np
from plugins.prognostication import features


def broken(values):
    values = np.asarray(values, dtype=np.float64).copy()
    for index, name in enumerate(features.FEATURE_NAMES):
        if name not in features.LOG_TRANSFORM_FEATURES:
            continue
        if values.ndim == 1:
            values[index] = np.log1p(max(values[index], 0.0))
        else:
            values[index] = np.log1p(np.maximum(values[index], 0.0))
    return values.astype(np.float32)


features.transform_features = broken

import plugins.prognostication.train as train
import plugins.prognostication.plugin as plugin

train.transform_features = broken
plugin.transform_features = broken
'''


def _run(plugin: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_prognostication_parity_offline.py",
        "-q",
        "--no-header",
    ]
    if plugin:
        env["PYTHONPATH"] = plugin + os.pathsep + env.get("PYTHONPATH", "")
        command += ["-p", "mutation_plugin"]
    return subprocess.run(
        command,
        cwd=PYTHON_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )


def _with_broken_transform() -> bool:
    """Run the gate with the old transform. True = the gate noticed."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mutation_plugin.py"
        path.write_text(BROKEN_TRANSFORM)
        result = _run(plugin=folder)
    return result.returncode != 0, result


def _with_broken_metadata() -> tuple[bool, subprocess.CompletedProcess]:
    """Run the gate with the scaling of the standardised table (0 and 1)."""
    backup = METADATA.with_suffix(".json.bak")
    shutil.copy2(METADATA, backup)
    try:
        metadata = json.loads(METADATA.read_text())
        metadata["feature_mean"] = [0.0] * len(metadata["feature_mean"])
        metadata["feature_std"] = [1.0] * len(metadata["feature_std"])
        METADATA.write_text(json.dumps(metadata, indent=2))
        result = _run()
    finally:
        shutil.copy2(backup, METADATA)
        backup.unlink(missing_ok=True)
    return result.returncode != 0, result


def main() -> int:
    print("the gate must fail when the fix is undone:\n")

    missed = []

    noticed, result = _with_broken_transform()
    print(f"  {'NOTICED' if noticed else 'MISSED  '}  the transform compressed the rows")
    if not noticed:
        missed.append("the transform compressed the rows")
        print(result.stdout[-1500:])

    noticed, result = _with_broken_metadata()
    print(
        f"  {'NOTICED' if noticed else 'MISSED  '}  the metadata carried the "
        f"statistics of the standardised table"
    )
    if not noticed:
        missed.append("the statistics of the standardised table")
        print(result.stdout[-1500:])

    if missed:
        print("\nthese defects are NOT caught:")
        for defect in missed:
            print(f"  - {defect}")
        return 1
    print("\nevery defect is caught.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
