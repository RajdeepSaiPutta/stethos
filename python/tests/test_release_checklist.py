"""Tests of the checklist of a release.

The checklist is the part of the build that answers a question about the
law and about the licences rather than about the code. It has to keep
answering it, and the test says so:

* a **research** release may go out, because nothing in the repository
  forbids one;
* a **commercial** release may **not** go out, because the licences of
  the four forms are missing and because nine of the features are
  medical devices that are cleared in no jurisdiction;
* the version of the interface, of the shell, of the sidecar and of the
  package are the same;
* every instrument has a placeholder and an expected result.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "release_checklist.py"


def _load():
    spec = importlib.util.spec_from_file_location("release_checklist", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checklist = _load()


def test_the_research_release_may_go_out():
    report = checklist.build_report("research")
    assert report["version_agrees"] is True
    assert report["feature_matrix"] == []
    assert report["instrument_coverage"] == []
    assert report["licence_blockers"] == []
    assert report["uncleared_features"] == []


def test_the_commercial_release_may_not_go_out():
    report = checklist.build_report("commercial")

    identifiers = {item["id"] for item in report["licence_blockers"]}
    for expected in ("act_form", "cat_form", "ccq_form", "epworth_form"):
        assert expected in identifiers, (
            f"the licence of {expected} is missing from the blockers of a "
            "commercial release"
        )
    for expected in ("emphysema_db", "nsclc_radiomics"):
        assert expected in identifiers, (
            f"the corpus {expected} is missing from the blockers of a "
            "commercial release"
        )
    for item in report["licence_blockers"]:
        assert item["reason"]
        assert item["action"]

    # Every feature that is not a calculator is a device, and a device
    # that is cleared nowhere may not be in a commercial build.
    features = {item["id"] for item in report["uncleared_features"]}
    for expected in ("breath", "cxr", "spirometry", "ct_quant", "fusion"):
        assert expected in features, (
            f"the feature {expected} is missing from the features that a "
            "commercial build may not carry"
        )
    assert "clinical_instruments" not in features, (
        "the published calculators are not devices in the United States and "
        "they are what a commercial build carries"
    )


def test_the_script_exits_with_zero_for_a_research_release():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--distribution", "research"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "the release may go out" in result.stdout


def test_the_script_exits_with_one_for_a_commercial_release():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--distribution", "commercial"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "the release may not go out" in result.stdout


def test_the_script_prints_a_report_as_json():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--json", "--distribution", "research"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["distribution"] == "research"
    assert report["version_agrees"] is True
    assert report["versions"]["package.json"]


def test_every_place_that_names_the_version_names_the_same_one():
    versions = checklist.version_sources()
    assert versions, "the checklist found no version"
    distinct = {value for value in versions.values() if value}
    assert len(distinct) == 1, (
        f"the versions do not agree: {versions}. The build that is published "
        "would not be the build that was tested"
    )


def test_every_instrument_has_its_test_data():
    problems = checklist.instrument_coverage()
    assert problems == []


def test_the_matrix_of_the_features_reports_no_failure():
    problems = checklist.feature_matrix_failures()
    assert problems == []
