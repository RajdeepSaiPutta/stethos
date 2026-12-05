#!/usr/bin/env python3
"""The checklist of a release.

A release is not a build. It is a build **and** a set of answers about
what the build may be used for, and the second half is the part that
this script reads.

The script answers three questions.

1. **May this build be published?** A research build is published as a
   research build. A commercial build may only be published when
   nothing stands between the repository and a sale, and the list of
   what stands in the way is read from the registry of the licences and
   from the registry of the regulatory classification. The list is not
   empty, and it does not become empty by writing more code: the forms
   of ACT, CAT, Epworth and CCQ need a licence from their rights
   holder, the corpora of the emphysema model and of the survival model
   do not allow a commercial use, and nine of the features are medical
   devices that are cleared in no jurisdiction.

2. **Do the versions agree?** The version of the interface, of the
   shell, of the sidecar and of the package have to be the same, or
   the build that is published is not the build that was tested.

3. **Does every feature still have its test data?** The matrix of the
   features has to have no failure in it, and every instrument has to
   have a placeholder and an expected result.

    python scripts/release_checklist.py                    # a research release
    python scripts/release_checklist.py --distribution commercial
    python scripts/release_checklist.py --json

The exit code is 0 when the release may go out and 1 when it may not.
A commercial release fails while a blocker is on the list, and the
script prints what has to happen for each one of them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"

if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))


# ---------------------------------------------------------------------------
# The questions
# ---------------------------------------------------------------------------


def version_sources() -> Dict[str, str]:
    """Every place the version of the build is written down."""
    sources: Dict[str, str] = {}

    package = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    sources["package.json"] = str(package.get("version", ""))

    tauri = json.loads(
        (REPO_ROOT / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    )
    sources["src-tauri/tauri.conf.json"] = str(tauri.get("version", ""))

    cargo = (REPO_ROOT / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', cargo, re.MULTILINE)
    sources["src-tauri/Cargo.toml"] = match.group(1) if match else ""

    pyproject = (PYTHON_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    sources["python/pyproject.toml"] = match.group(1) if match else ""

    main = (PYTHON_ROOT / "api" / "main.py").read_text(encoding="utf-8")
    match = re.search(r'version\s*=\s*"([^"]+)"', main)
    sources["python/api/main.py"] = match.group(1) if match else ""

    return sources


def feature_matrix_failures() -> List[str]:
    """The failures of the matrix of the features, if there are any."""
    path = REPO_ROOT / "docs" / "FEATURE_MATRIX.md"
    if not path.exists():
        return ["docs/FEATURE_MATRIX.md is missing: run scripts/verify_all_features.py"]
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^\s*failures:\s*(\d+)\s*$", text, re.MULTILINE)
    if match is None:
        return []
    if int(match.group(1)) == 0:
        return []
    return [
        f"the matrix of the features reports {match.group(1)} failures: "
        "run scripts/verify_all_features.py and fix them"
    ]


def instrument_coverage() -> List[str]:
    """Does every instrument have a placeholder and an expected result?"""
    from clinical import SCORE_IDS

    folder = REPO_ROOT / "test-data" / "clinical-scores"
    index_path = folder / "index.json"
    expected_path = folder / "expected-results.json"
    if not index_path.exists() or not expected_path.exists():
        return ["the test data of the clinical instruments is missing"]

    index = json.loads(index_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8")).get("results", {})
    known = {item["score_id"] for item in index.get("instruments", [])}
    missing = sorted(set(SCORE_IDS) - known)
    problems: List[str] = []
    if missing:
        problems.append(
            f"{len(missing)} instruments have no placeholder: {', '.join(missing[:8])}"
        )
    missing_expected = sorted(set(SCORE_IDS) - set(expected))
    if missing_expected:
        problems.append(
            f"{len(missing_expected)} instruments have no expected result: "
            f"{', '.join(missing_expected[:8])}"
        )
    return problems


def licence_blockers(distribution: str) -> List[Dict[str, str]]:
    """What stands between the repository and a commercial sale."""
    from compliance.licences import commercial_release_blockers

    if distribution != "commercial":
        return []
    return commercial_release_blockers()


def uncleared_features(distribution: str) -> List[Dict[str, str]]:
    """The features that are medical devices and are cleared nowhere."""
    from compliance.regulatory import records

    if distribution != "commercial":
        return []
    uncleared: List[Dict[str, str]] = []
    for item in records():
        if item.classification == "non_device_cdss":
            continue
        uncleared.append({
            "id": item.id,
            "name": item.feature,
            "classification": item.classification,
            "why": item.basis,
        })
    return uncleared


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def build_report(distribution: str) -> Dict[str, Any]:
    versions = version_sources()
    distinct = sorted({value for value in versions.values() if value})
    return {
        "distribution": distribution,
        "versions": versions,
        "version_agrees": len(distinct) <= 1,
        "feature_matrix": feature_matrix_failures(),
        "instrument_coverage": instrument_coverage(),
        "licence_blockers": licence_blockers(distribution),
        "uncleared_features": uncleared_features(distribution),
    }


def print_report(report: Dict[str, Any]) -> None:
    distribution = report["distribution"]
    print("The checklist of the release")
    print("===========================")
    print(f"distribution: {distribution}")
    print("")

    versions = report["versions"]
    print("the versions")
    for name, value in versions.items():
        print(f"  {name:<34} {value or '(none)'}")
    if report["version_agrees"]:
        print("  every place names the same version")
    else:
        print("  THE VERSIONS DO NOT AGREE: the build that is published is not "
              "the build that was tested")
    print("")

    print("the test data")
    for problem in report["feature_matrix"] + report["instrument_coverage"]:
        print(f"  ✗ {problem}")
    if not report["feature_matrix"] and not report["instrument_coverage"]:
        print("  every feature has its placeholder, its expected result and no "
              "failure in the matrix")
    print("")

    if distribution == "commercial":
        print("what stands between the repository and a sale")
        blockers = report["licence_blockers"]
        if not blockers:
            print("  nothing on the list")
        for item in blockers:
            print(f"  ✗ [{item['kind']}] {item['id']}: {item['reason']}")
            print(f"      {item['action']}")
        print("")

        print("the features that a commercial build may not carry")
        for item in report["uncleared_features"]:
            print(f"  ✗ {item['id']} ({item['classification']}): {item['why']}")
        print("")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distribution",
        choices=("research", "commercial"),
        default=os.environ.get("STETHOS_DISTRIBUTION", "research"),
        help="the distribution of the build that is being published",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON",
    )
    args = parser.parse_args()

    report = build_report(args.distribution)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_report(report)

    failures: List[str] = []
    if not report["version_agrees"]:
        failures.append("the versions do not agree")
    failures.extend(report["feature_matrix"])
    failures.extend(report["instrument_coverage"])
    if args.distribution == "commercial":
        for item in report["licence_blockers"]:
            failures.append(
                f"the licence of {item['id']} does not allow a commercial release"
            )
        for item in report["uncleared_features"]:
            failures.append(
                f"a commercial build may not carry the feature {item['id']}: it is "
                "a device and it is cleared in no jurisdiction"
            )

    if failures:
        if not args.json:
            print("the release may not go out:")
            for failure in failures:
                print(f"  ✗ {failure}")
        return 1

    if not args.json:
        print("the release may go out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
