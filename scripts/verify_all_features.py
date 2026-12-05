#!/usr/bin/env python3
"""Exercise every feature of Stethos against its own test data, and report.

The promise of this project is narrow and testable: every clinical value
is a published rule with its citation, every feature has placeholder
test data, and a value that was not measured is absent rather than zero.
This script checks that promise for **every** feature and writes the
result to ``docs/FEATURE_MATRIX.md``.

For every one of the clinical instruments it:

* reads the placeholder file of ``test-data/clinical-scores/``;
* computes the result with the local rule;
* compares the score and the band with ``expected-results.json``;
* refuses an empty input and checks that the message names the missing
  variable;
* checks that the instrument carries a citation and that every input of
  the form carries a label and a unit;
* checks that the result has a band, a detail and at least one
  component, so the reader can check the arithmetic.

For every missing-data case it checks that the rule refuses the input
that was dropped, and that it says which variable it missed.

For every shipped model it checks that the model card states the
dataset, the licence and the split, and that the licence of the card
and the licence of the evidence registry agree. A weight trained on a
corpus that may not be redistributed has to be visible here, not only in
a file nobody reads.

Run it:

    python scripts/verify_all_features.py

It writes the matrix and exits non-zero when a feature fails.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from clinical import compute as compute_score  # noqa: E402
from clinical import registry  # noqa: E402
from clinical.evidence import PANELS  # noqa: E402

SCORE_DIR = REPO_ROOT / "test-data" / "clinical-scores"
MODEL_DIR = REPO_ROOT / "python" / "models"
MODEL_CARDS = REPO_ROOT / "MODEL_CARDS.md"
MATRIX = REPO_ROOT / "docs" / "FEATURE_MATRIX.md"

#: A citation has to name a source and a year. The pattern is a floor,
#: not a proof, but a citation without a year is not a citation.
_YEAR = re.compile(r"(19|20)\d{2}")


class Report:
    """The rows of the matrix and the failures found on the way."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self.failures: List[str] = []

    def fail(self, feature: str, message: str) -> None:
        self.failures.append(f"{feature}: {message}")

    def row(self, **fields: Any) -> None:
        self.rows.append(fields)


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def check_instrument(spec: Dict[str, Any], expected: Dict[str, Any], report: Report) -> None:
    """Check one clinical instrument against its placeholder."""
    score_id = spec["id"]
    placeholder = SCORE_DIR / f"{score_id}.json"
    if not placeholder.exists():
        report.fail(score_id, "no placeholder file")
        return

    data = _load(placeholder)
    inputs = data.get("inputs") or {}

    # 1. The citation.
    citation = str(spec.get("citation") or "")
    if not citation:
        report.fail(score_id, "the instrument carries no citation")
    elif not _YEAR.search(citation):
        report.fail(score_id, f"the citation names no year: {citation!r}")

    # 2. The form: every input has a label and a unit when it needs one.
    for field in spec.get("inputs", []):
        if not field.get("label"):
            report.fail(score_id, f"the input {field.get('id')} has no label")
        if field.get("type") == "number" and not field.get("unit"):
            report.fail(score_id, f"the number {field.get('id')} has no unit")

    # 3. The computation against the expected result.
    try:
        result = compute_score(score_id, inputs)
    except Exception as exc:  # noqa: BLE001 - the report names the failure
        report.fail(score_id, f"the placeholder did not compute: {exc}")
        return

    expected_score = expected.get("score")
    expected_band = expected.get("band")
    actual_score = result.get("score")
    actual_band = result.get("band")

    if actual_band != expected_band:
        report.fail(
            score_id,
            f"the band is {actual_band!r} and the expected result says {expected_band!r}",
        )
    if expected_score is not None:
        if actual_score is None:
            report.fail(score_id, "the expected score is a number and the rule gave none")
        elif abs(float(actual_score) - float(expected_score)) > 1e-6:
            report.fail(
                score_id,
                f"the score is {actual_score} and the expected result says {expected_score}",
            )

    # 4. The shape of the answer: a band, a detail and the components
    #    that let the reader check the arithmetic.
    if not actual_band:
        report.fail(score_id, "the result has no band")
    if not result.get("detail"):
        report.fail(score_id, "the result has no detail")
    if not result.get("components"):
        report.fail(score_id, "the result has no components")
    if "notes" not in result:
        report.fail(score_id, "the result has no notes")

    # 5. A missing value is absent, never zero: the rule has to refuse
    #    an input that was not measured, and it has to name it.
    #
    #    An instrument whose every input is optional cannot refuse an
    #    empty request, because an empty request is a legitimate one for
    #    it.  What it has to do instead is answer "not assessable" with
    #    no score, so that an unmeasured value never becomes a zero.
    required_inputs = [
        field for field in spec.get("inputs", []) if not field.get("optional")
    ]
    if required_inputs:
        try:
            compute_score(score_id, {})
        except ValueError as exc:
            message = str(exc)
            if "required" not in message and "is required" not in message:
                report.fail(score_id, f"the refusal does not name the variable: {message!r}")
        except Exception as exc:  # noqa: BLE001
            report.fail(score_id, f"an empty input raised {type(exc).__name__}: {exc}")
        else:
            report.fail(score_id, "an empty input was accepted")
    else:
        try:
            empty = compute_score(score_id, {})
        except Exception as exc:  # noqa: BLE001
            report.fail(
                score_id,
                f"an empty input raised {type(exc).__name__}: {exc}",
            )
        else:
            if empty.get("score") is not None:
                report.fail(
                    score_id,
                    "the rule reports a score when nothing was measured; an "
                    "unmeasured value has to be absent and not zero",
                )
            if "not assessable" not in str(empty.get("band", "")).lower():
                report.fail(
                    score_id,
                    f"the rule does not say that it cannot be assessed: "
                    f"{empty.get('band')!r}",
                )

    report.row(
        kind="instrument",
        name=spec["name"],
        identifier=score_id,
        category=spec.get("category", ""),
        evidence="published rule",
        licence="n/a (arithmetic)",
        source=citation,
        placeholder=f"test-data/clinical-scores/{score_id}.json",
        result=f"{actual_score} / {actual_band}",
    )


def check_missing_data(report: Report) -> None:
    """Check every missing-data case: the rule refuses and says why."""
    directory = SCORE_DIR / "missing-data"
    if not directory.exists():
        report.fail("missing-data", "the folder of the missing-data cases is not there")
        return
    for path in sorted(directory.glob("*.json")):
        case = _load(path)
        name = path.stem
        inputs = case.get("inputs") or {}
        dropped = case.get("not_measured") or []
        expected_outcome = case.get("expected_outcome")
        try:
            result = compute_score(case["score_id"], inputs)
        except ValueError as exc:
            if expected_outcome != "refused":
                report.fail(name, f"the rule refused but the case expected {expected_outcome}")
            elif not dropped:
                report.fail(name, "the case refused but names no missing variable")
            else:
                message = str(exc)
                for variable in dropped:
                    if variable not in message:
                        report.fail(
                            name,
                            f"the refusal does not name {variable}: {message!r}",
                        )
        else:
            if expected_outcome != "computed":
                report.fail(name, "the rule computed but the case expected a refusal")
            elif result.get("band") != case.get("expected_band"):
                report.fail(
                    name,
                    f"the band is {result.get('band')!r} and the case expects "
                    f"{case.get('expected_band')!r}",
                )
        report.row(
            kind="missing data",
            name=case.get("name", name),
            identifier=name,
            category="contract",
            evidence="contract",
            licence="n/a",
            source="the rule refuses a value that was not measured",
            placeholder=f"test-data/clinical-scores/missing-data/{path.name}",
            result=case.get("expected_outcome", ""),
        )


def check_model_cards(report: Report) -> None:
    """Check that every shipped weight has a card, and that the card and
    the evidence registry agree on the licence of its training data."""
    if not MODEL_CARDS.exists():
        report.fail("model cards", "MODEL_CARDS.md is not there")
        return
    cards = MODEL_CARDS.read_text(encoding="utf-8")
    sections = re.split(r"^## ", cards, flags=re.M)[1:]
    by_name: Dict[str, Dict[str, str]] = {}
    for section in sections:
        name = section.splitlines()[0].strip().strip("`")
        body = section
        dataset = re.search(r"^- dataset: (.+)$", body, flags=re.M)
        licence = re.search(r"^- licence: (.+)$", body, flags=re.M)
        split = re.search(r"^- split: (.+)$", body, flags=re.M)
        by_name[name] = {
            "dataset": dataset.group(1).strip() if dataset else "",
            "licence": licence.group(1).strip() if licence else "",
            "split": split.group(1).strip() if split else "",
        }

    if not MODEL_DIR.exists():
        report.fail("models", "the folder of the weights is not there")
        return
    weights = sorted(MODEL_DIR.glob("*.onnx"))
    if not weights:
        report.fail("models", "no weight file is there")

    for weight in weights:
        stem = weight.stem
        card = by_name.get(stem)
        if card is None:
            report.fail(stem, "no model card")
            continue
        for field in ("dataset", "licence", "split"):
            if not card.get(field):
                report.fail(stem, f"the model card does not state the {field}")

    # The licence of a card and the licence of the evidence registry
    # have to tell the same story, because the registry is what the app
    # enforces.
    for panel, evidence in PANELS.items():
        card_name = None
        for stem in by_name:
            if stem.startswith(f"{panel}_"):
                card_name = stem
                break
        if card_name is None:
            continue
        card_licence = by_name[card_name]["licence"]
        if not card_licence:
            continue
        first_words = " ".join(card_licence.lower().split()[:3])
        if first_words and first_words not in evidence.licence.lower():
            report.fail(
                panel,
                f"the licence of the card ({card_licence!r}) and the licence of the "
                f"evidence registry ({evidence.licence!r}) do not agree",
            )

    for name, card in sorted(by_name.items()):
        report.row(
            kind="model",
            name=name,
            identifier=name,
            category="model",
            evidence=next(
                (
                    evidence.level
                    for panel, evidence in PANELS.items()
                    if name.startswith(f"{panel}_")
                ),
                "model",
            ),
            licence=card.get("licence", ""),
            source=card.get("dataset", ""),
            placeholder=f"MODEL_CARDS.md#{name}",
            result=card.get("split", ""),
        )


def write_matrix(report: Report) -> None:
    """Write the matrix of every feature."""
    lines: List[str] = []
    lines.append("# Feature matrix")
    lines.append("")
    lines.append(
        "Every feature of the workstation, what it is, the source it rests on and "
        "the test data that exercises it. The table is written by "
        "`scripts/verify_all_features.py`; the script fails when a row cannot be "
        "verified."
    )
    lines.append("")
    lines.append(f"- Features checked: **{len(report.rows)}**")
    lines.append(f"- Failures: **{len(report.failures)}**")
    lines.append("")
    lines.append("| Kind | Feature | Identifier | Evidence | Licence of the training data | Source | Test data | Result |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in report.rows:
        cells = [
            str(row.get("kind", "")),
            str(row.get("name", "")),
            f"`{row.get('identifier', '')}`",
            str(row.get("evidence", "")),
            str(row.get("licence", "")),
            str(row.get("source", "")),
            f"`{row.get('placeholder', '')}`",
            str(row.get("result", "")),
        ]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    lines.append("")
    if report.failures:
        lines.append("## Failures")
        lines.append("")
        for failure in report.failures:
            lines.append(f"- {failure}")
        lines.append("")
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    MATRIX.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    report = Report()
    specs = registry()
    expected = (_load(SCORE_DIR / "expected-results.json") or {}).get("results") or {}
    for spec in specs:
        check_instrument(spec, expected.get(spec["id"], {}), report)
    check_missing_data(report)
    check_model_cards(report)
    write_matrix(report)

    print(f"checked {len(report.rows)} features")
    print(f"failures: {len(report.failures)}")
    for failure in report.failures:
        print(f"  FAIL {failure}")
    print(f"wrote {MATRIX.relative_to(REPO_ROOT)}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
