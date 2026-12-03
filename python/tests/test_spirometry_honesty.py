"""Tests for what the spirometry station is allowed to say.

The station runs a model that was trained on synthetic pulmonary
function traces.  Three things follow from that, and all three are
covered here:

* the ratio FEV₁/FVC that the reports call "measured" has to be the
  measured one - the estimate of the model may not take its name;
* a change over time compares two **measured** visits of the **same**
  patient, so a first visit has no change and not a "stable" one;
* a value that was not measured is absent, not zero.
"""

from __future__ import annotations

import numpy as np
import pytest

from plugins.base import InferenceInput
from plugins.legacy_specs import PFT_PARAMETERS
from plugins.spirometry import SpirometryPlugin


def _input(records, path: str = "") -> InferenceInput:
    return InferenceInput(modality="spirometry", data_path=path, data=records)


def _raw(
    measured: dict | None,
    present: list[str] | None = None,
    pattern_logits: tuple[float, float, float, float] = (0.0, 3.0, 0.0, 0.0),
) -> dict:
    """The output of the model, built by hand.

    The test does not need a network to say what the station does with
    the numbers: the raw output is the contract between the model and
    the post-processing.
    """
    raw: dict = {
        "predicted": np.arange(len(PFT_PARAMETERS), dtype=np.float64) + 1.0,
        "pattern_logits": np.asarray(pattern_logits, dtype=np.float64),
    }
    if measured is not None:
        row = [float(measured.get(p, 0.0)) for p in PFT_PARAMETERS]
        raw["measured"] = np.asarray([row], dtype=np.float32)
        raw["present"] = present if present is not None else list(measured)
    return raw


def _options(patient_id: str | None = None, sex: str | None = None) -> dict:
    """The options of a request."""
    options: dict = {}
    if patient_id is not None:
        options["patient_id"] = patient_id
    if sex is not None:
        options["patient_demographics"] = {"sex": sex}
    return options


def _plugin() -> SpirometryPlugin:
    return SpirometryPlugin()


def test_the_ratio_is_the_measured_one():
    """The report calls the ratio "the measured FEV1/FVC"."""
    plugin = _plugin()
    output = plugin.postprocess(
        _raw({"FVC": 2.9, "FEV1": 1.7}), _options()
    )
    results = output.results

    assert results["fev1_fvc_ratio"] == pytest.approx(1.7 / 2.9, abs=1e-6)
    # The model predicts a ratio as well, and it stays in the table of
    # the estimates.
    assert "FEV1_FVC" in results["predicted_values"]
    assert results["predicted_values"]["FEV1_FVC"] != results["fev1_fvc_ratio"]


def test_a_ratio_that_was_not_measured_is_absent():
    """A record without FVC and FEV1 has no ratio - and the station
    does not borrow the estimate of the model for it."""
    plugin = _plugin()
    output = plugin.postprocess(
        _raw({"PEF": 8.5}, {"PEF"}, pattern_logits=(3.0, 0.0, 0.0, 0.0)),
        _options(),
    )
    results = output.results

    assert results["fev1_fvc_ratio"] is None
    assert "FEV1_FVC" not in results["measured_values"]


def test_the_first_visit_has_no_change():
    """A change over time compares two visits.

    The first visit of a patient is not a "stable" patient: it is a
    patient with no history yet.  The old answer was "stable" for every
    first visit, and a missing FEV1 left a zero behind, which made the
    second visit look like an improvement.
    """
    plugin = _plugin()
    first = plugin.postprocess(
        _raw({"FVC": 2.9, "FEV1": 1.7}), _options("P-1", "male")
    )
    assert first.results["trend"] is None
    assert first.results["change"]["direction"] is None
    assert first.results["change"]["change_l"] is None


def test_the_change_compares_the_measured_values_of_the_same_patient():
    plugin = _plugin()
    plugin.postprocess(_raw({"FVC": 2.9, "FEV1": 1.7}), _options("P-1", "male"))

    # The second visit is lower: the change says so, with the numbers.
    falling = plugin.postprocess(
        _raw({"FVC": 2.6, "FEV1": 1.4}), _options("P-1", "male")
    )
    change = falling.results["change"]
    assert falling.results["trend"] == "fell"
    assert change["change_l"] == pytest.approx(-0.3, abs=1e-6)
    assert change["change_percent"] == pytest.approx(-17.6, abs=0.1)
    # The FEV1Q of the standard: the FEV1 divided by 0.5 L for a man.
    assert change["fev1q_current"] == pytest.approx(2.8, abs=1e-6)
    assert change["fev1q_previous"] == pytest.approx(3.4, abs=1e-6)
    assert "ERS/ATS" in change["citation"]


def test_a_visit_that_holds_its_ground_says_so():
    plugin = _plugin()
    plugin.postprocess(_raw({"FVC": 2.9, "FEV1": 1.7}), _options("P-1", "male"))
    steady = plugin.postprocess(
        _raw({"FVC": 2.9, "FEV1": 1.7}), _options("P-1", "male")
    )
    assert steady.results["trend"] == "unchanged"
    assert steady.results["change"]["change_l"] == pytest.approx(0.0, abs=1e-9)


def test_the_change_never_crosses_two_patients():
    """The sidecar serves one machine with many patients.

    A change that compares the visit of one patient with the visit of
    another is not a change at all, and the old answer made exactly
    that comparison.
    """
    plugin = _plugin()
    plugin.postprocess(_raw({"FVC": 2.9, "FEV1": 1.7}), _options("P-1", "male"))

    other = plugin.postprocess(
        _raw({"FVC": 2.6, "FEV1": 1.4}), _options("P-2", "male")
    )
    assert other.results["trend"] is None


def test_without_a_patient_there_is_no_comparison():
    """The workstation cannot tell whether the last visit it saw was
    the same person, so it says nothing."""
    plugin = _plugin()
    plugin.postprocess(_raw({"FVC": 2.9, "FEV1": 1.7}), _options())
    second = plugin.postprocess(_raw({"FVC": 2.6, "FEV1": 1.4}), _options())
    assert second.results["trend"] is None


def test_a_visit_without_a_fev1_has_no_change():
    """A change that compares a value with nothing is not a change."""
    plugin = _plugin()
    plugin.postprocess(_raw({"FVC": 2.9, "FEV1": 1.7}), _options("P-1", "male"))

    # The second visit has no FEV1 at all.
    without = plugin.postprocess(
        _raw({"PEF": 8.5}, {"PEF"}), _options("P-1", "male")
    )
    assert without.results["trend"] is None
    assert without.results["change"]["change_l"] is None


def test_the_visits_of_one_file_are_compared():
    """A file of a patient with several visits holds all of them."""
    plugin = _plugin()

    def _row(fvc: float, fev1: float) -> list[float]:
        values = {"FVC": fvc, "FEV1": fev1}
        return [float(values.get(p, 0.0)) for p in PFT_PARAMETERS]

    raw = {
        "predicted": np.arange(len(PFT_PARAMETERS), dtype=np.float64) + 1.0,
        "pattern_logits": np.asarray([0.0, 3.0, 0.0, 0.0]),
        "measured": np.asarray([_row(2.9, 1.7), _row(2.6, 1.4)], dtype=np.float32),
        "present": ["FVC", "FEV1"],
    }
    output = plugin.postprocess(raw, _options(sex="male"))
    assert output.results["trend"] == "fell"
    assert output.results["change"]["change_l"] == pytest.approx(-0.3, abs=1e-6)


def test_the_record_of_the_test_carries_the_demographics():
    """A test entered with the age and the height of the patient in it
    has them - and the reference equations need them.

    The workstation used to read the demographics from the request
    only, so the live session - which measures the test in the app and
    hands the numbers over with the age and the sex of the patient in
    the record - got "no reference values" for a test that had all of
    them.
    """
    plugin = _plugin()
    record = {
        "date": "2026-12-03",
        "age": 68,
        "sex": "male",
        "height_cm": 172.0,
        "parameters": {"FVC": 2.9, "FEV1": 1.7, "PEF": 8.5},
    }
    prepared = plugin.preprocess(_input(record))
    assert prepared["demographics"]["age"] == 68
    assert prepared["demographics"]["sex"] == "male"
    assert prepared["demographics"]["height_cm"] == 172.0

    raw = {
        "predicted": np.arange(len(PFT_PARAMETERS), dtype=np.float64) + 1.0,
        "pattern_logits": np.asarray([0.0, 3.0, 0.0, 0.0]),
        "measured": np.asarray(
            [[2.9, 1.7, 0.0, 0.0, 8.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32
        ),
        "present": ["FVC", "FEV1", "PEF"],
        "demographics": prepared["demographics"],
    }
    output = plugin.postprocess(raw, _options())
    reference = output.results["reference_values"]
    assert reference["available"] is True, reference.get("reason")
    assert reference["equations"] == "GLI-2012"
    # The reference block says which age, sex and height it used.
    assert reference["age_years"] == 68
    assert reference["sex"] == "male"
    assert reference["height_cm"] == 172.0


def test_without_the_reference_values_there_is_no_gold_stage():
    """The stage is the measured FEV1 against the **reference** value
    of the GLI-2012 equations.

    The workstation used to fall back on the prediction of the model
    when the reference values were missing - and that prediction comes
    from a model trained on synthetic traces.  A clinical grade may not
    be built on it.
    """
    plugin = _plugin()
    raw = {
        "predicted": np.arange(len(PFT_PARAMETERS), dtype=np.float64) + 1.0,
        # An obstructive pattern.
        "pattern_logits": np.asarray([0.0, 3.0, 0.0, 0.0]),
        "measured": np.asarray(
            [[2.9, 1.7, 0.0, 0.0, 8.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32
        ),
        "present": ["FVC", "FEV1", "PEF"],
    }
    output = plugin.postprocess(raw, _options())
    assert output.results["gold_stage"] is None
    assert "no GOLD stage" in output.results["clinical_note"]

    # With the demographics of the patient, the stage is there.
    with_demographics = dict(raw)
    with_demographics["demographics"] = {
        "age": 68,
        "sex": "male",
        "height_cm": 172.0,
    }
    staged = plugin.postprocess(with_demographics, _options())
    assert staged.results["gold_stage"], "the stage is missing with the reference values"
    assert staged.results["gold_stage"].startswith("GOLD")


def test_a_demographic_that_is_not_there_does_not_erase_one_that_is():
    """The patient record of a patient without an age holds `age:
    None`.  That must not erase the age of the test."""
    plugin = _plugin()
    raw = {
        "predicted": np.arange(len(PFT_PARAMETERS), dtype=np.float64) + 1.0,
        "pattern_logits": np.asarray([0.0, 3.0, 0.0, 0.0]),
        "measured": np.asarray(
            [[2.9, 1.7, 0.0, 0.0, 8.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32
        ),
        "present": ["FVC", "FEV1", "PEF"],
        "demographics": {"age": 68, "sex": "male", "height_cm": 172.0},
    }
    options = _options()
    options["patient_demographics"] = {"age": None, "sex": "male", "height_cm": None}
    output = plugin.postprocess(raw, options)
    reference = output.results["reference_values"]
    assert reference["available"] is True, reference.get("reason")
    assert reference["age_years"] == 68
    assert reference["height_cm"] == 172.0
