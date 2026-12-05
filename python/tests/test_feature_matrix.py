"""Every feature of the workstation, checked against its own test data.

The script ``scripts/verify_all_features.py`` does the work and writes
the matrix. This test runs it, so a feature that stops matching its
placeholder, loses its citation, loses the unit of one of its inputs or
loses the refusal of a missing value fails the quality gate.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "verify_all_features.py"


def test_every_feature_matches_its_test_data():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "the feature matrix found a problem:\n"
        f"{result.stdout}\n{result.stderr}"
    )
    assert "failures: 0" in result.stdout, result.stdout
