"""Tests for the change of a lung function measurement over time.

The rule is the one of the ERS/ATS technical standard of 2022: the
FEV1Q index (Box 3), and the absence of a number that would say whether
a change is significant.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from clinical.pft_change import (  # noqa: E402
    FEV1Q_CITATION,
    change,
    fev1q,
)


def test_the_fev1q_of_a_man_and_of_a_woman():
    """The index is the FEV1 divided by 0.5 L for a man and 0.4 L for
    a woman - the first percentile of the FEV1 of adults with lung
    disease (Box 3 of the standard)."""
    assert fev1q(1.7, "male") == pytest.approx(3.4)
    assert fev1q(1.6, "female") == pytest.approx(4.0)
    # The spellings of the record are all the same thing.
    assert fev1q(1.7, "M") == pytest.approx(3.4)
    assert fev1q(1.6, "F") == pytest.approx(4.0)


def test_a_sex_that_is_not_known_has_no_fev1q():
    """The denominator of the index is different for men and women, so
    a patient without a sex has no index - and not one that was
    guessed."""
    assert fev1q(1.7, None) is None
    assert fev1q(1.7, "") is None
    assert fev1q(1.7, "other") is None


def test_a_measurement_that_is_not_a_number_has_no_fev1q():
    assert fev1q(None, "male") is None
    assert fev1q("not a number", "male") is None
    assert fev1q(float("nan"), "male") is None
    assert fev1q(0.0, "male") is None


def test_the_change_is_the_difference_of_the_two_measurements():
    answer = change(1.55, 1.70, "male")

    assert answer["change_l"] == pytest.approx(-0.15)
    assert answer["change_percent"] == pytest.approx(-8.8235, abs=0.001)
    assert answer["direction"] == "fell"
    assert answer["fev1q_current"] == pytest.approx(3.1)
    assert answer["fev1q_previous"] == pytest.approx(3.4)
    assert answer["fev1q_change"] == pytest.approx(-0.3)
    assert answer["citation"] == FEV1Q_CITATION


def test_the_change_of_a_rising_measurement():
    answer = change(1.9, 1.7, "female")

    assert answer["direction"] == "rose"
    assert answer["change_l"] == pytest.approx(0.2)
    assert answer["change_percent"] == pytest.approx(11.76, abs=0.01)


def test_an_unchanged_measurement():
    answer = change(1.7, 1.7, "male")

    assert answer["direction"] == "unchanged"
    assert answer["change_l"] == pytest.approx(0.0)
    assert answer["change_percent"] == pytest.approx(0.0)


def test_without_a_previous_measurement_there_is_no_change():
    """A change over time compares two values.  With one of them
    missing the change is absent - and not zero."""
    answer = change(1.7, None, "male")

    assert answer["direction"] is None
    assert answer["change_l"] is None
    assert answer["change_percent"] is None
    assert answer["fev1q_previous"] is None
    assert answer["fev1q_change"] is None
    # The current measurement is still reported.
    assert answer["fev1q_current"] == pytest.approx(3.4)


def test_the_citation_names_the_standard_and_the_box():
    assert "ERS/ATS" in FEV1Q_CITATION
    assert "2022" in FEV1Q_CITATION
    assert "Box 3" in FEV1Q_CITATION
