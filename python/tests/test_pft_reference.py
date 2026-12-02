"""Tests for the pulmonary function reference equations.

The reference values are the ones of the GLI-2012 equations. The
expected numbers in these tests were checked against an independent
implementation of the published look-up tables (``pyspiro``), which
agrees with this one to the rounding of the tables themselves - about
2e-5 in relative terms for the predicted value.

The GLI's own calculator could not be used as the oracle: its web
endpoint is behind a reCAPTCHA and its API needs a paid key. The
cross-check against a second implementation of the same published
tables is what stands behind the numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from clinical.pft_reference import (  # noqa: E402
    GLI_CITATION,
    lower_limit_of_normal,
    predicted_value,
    reference_values,
    upper_limit_of_normal,
    z_score,
)


def test_the_citation_is_carried_with_the_values():
    result = reference_values(45, "male", 175, {"FEV1": 3.0})
    assert result["available"] is True
    assert result["citation"] == GLI_CITATION
    assert "Quanjer" in result["citation"]
    assert "2012" in result["citation"]


def test_the_predicted_value_of_a_man_of_45_years_and_175_cm():
    """The GLI-2012 equations, checked against a second implementation."""
    predicted = predicted_value("FEV1", 45, "male", 175)
    assert predicted == pytest.approx(3.937167, abs=1e-4)

    fvc = predicted_value("FVC", 45, "male", 175)
    assert fvc == pytest.approx(4.937145, abs=1e-4)


def test_the_predicted_value_of_a_woman_of_62_years_and_160_cm():
    assert predicted_value("FEV1", 62.5, "female", 160) == pytest.approx(
        2.346211, abs=1e-4
    )
    assert predicted_value("FVC", 62.5, "female", 160) == pytest.approx(
        2.980836, abs=1e-4
    )


def test_the_predicted_value_of_a_child_of_9_years():
    """The equations cover the age of three years and up."""
    assert predicted_value("FEV1", 9, "male", 128) == pytest.approx(
        1.623504, abs=1e-4
    )


def test_the_ethnicity_changes_the_predicted_value():
    """A person of another ethnic group has another predicted value."""
    caucasian = predicted_value("FEV1", 30, "male", 182)
    north_east_asian = predicted_value(
        "FEV1", 30, "male", 182, "northeast_asian"
    )
    assert north_east_asian != caucasian
    assert north_east_asian == pytest.approx(4.565107, abs=1e-4)


def test_the_z_score_and_the_limits_of_a_measurement():
    result = reference_values(
        45, "male", 175, {"FEV1": 3.0, "FVC": 4.2}
    )
    assert result["available"] is True
    values = result["values"]

    assert values["FEV1"]["z_score"] == pytest.approx(-1.844548, abs=1e-4)
    assert values["FEV1"]["lower_limit_of_normal"] == pytest.approx(
        3.104172, abs=1e-4
    )
    assert values["FEV1"]["upper_limit_of_normal"] == pytest.approx(
        4.734367, abs=1e-4
    )
    assert values["FEV1"]["percent_predicted"] == pytest.approx(76.1969, abs=1e-3)

    # A FEV1 of 3.0 L in a man of this size is below the lower limit of
    # normal; the FVC of 4.2 L is not.
    assert values["FEV1"]["below_lower_limit_of_normal"] is True
    assert values["FVC"]["below_lower_limit_of_normal"] is False
    assert values["FVC"]["above_upper_limit_of_normal"] is False


def test_the_ratio_is_a_ratio_and_not_a_volume():
    result = reference_values(45, "male", 175, {"FEV1_FVC": 0.71})
    entry = result["values"]["FEV1_FVC"]
    assert entry["unit"] == "ratio"
    # The predicted ratio of this man is 0.8007; the independent
    # implementation of the same published table gives 0.800704.
    assert entry["predicted"] == pytest.approx(0.800704, abs=1e-4)
    assert entry["measured"] == pytest.approx(0.71)
    assert entry["z_score"] == pytest.approx(-1.425997, abs=1e-3)


def test_a_measurement_that_was_not_made_is_absent_and_not_zero():
    """The rule of the record: a value that was not measured is absent.

    A FEV1 of zero and a FEV1 that was not measured are two different
    statements, and only one of them may be in the record.
    """
    result = reference_values(45, "male", 175, {"FVC": 4.2})
    assert "FEV1" not in result["values"]
    assert "FVC" in result["values"]


def test_without_the_demographics_there_is_no_reference_value():
    """The equations need an age, a sex and a height.

    When the record does not hold them, the reference values are
    absent and the reason says why. They are not zero.
    """
    for missing in ("age", "sex", "height"):
        arguments = {"age": 45, "sex": "male", "height_cm": 175}
        key = "height_cm" if missing == "height" else missing
        arguments[key] = None
        result = reference_values(
            arguments["age"],
            arguments["sex"],
            arguments["height_cm"],
            {"FEV1": 3.0},
        )
        assert result["available"] is False
        assert missing in result["reason"]
        assert "values" not in result

def test_a_child_under_three_years_is_outside_the_equations():
    result = reference_values(2, "male", 90, {"FEV1": 0.8})
    assert result["available"] is False
    assert "3" in result["reason"]


def test_a_height_outside_the_range_is_refused():
    result = reference_values(45, "male", 300, {"FEV1": 3.0})
    assert result["available"] is False
    assert "height" in result["reason"]


def test_an_unknown_sex_is_refused_and_not_guessed():
    result = reference_values(45, "not a sex", 175, {"FEV1": 3.0})
    assert result["available"] is False
    assert "sex" in result["reason"]


def test_the_lower_limit_is_the_fifth_percentile_and_the_upper_the_ninety_fifth():
    """The limits have to sit where the standardisation puts them."""
    l, m, s = 0.5, 4.0, 0.12
    # A measurement at the fifth percentile has a z-score of -1.645.
    measured_at_lln = lower_limit_of_normal("FEV1", 45, "male", 175)
    assert z_score(measured_at_lln, "FEV1", 45, "male", 175) == pytest.approx(
        -1.6448536, abs=1e-4
    )
    measured_at_uln = upper_limit_of_normal("FEV1", 45, "male", 175)
    assert z_score(measured_at_uln, "FEV1", 45, "male", 175) == pytest.approx(
        1.6448536, abs=1e-4
    )
    # And the predicted value has a z-score of zero.
    assert z_score(
        predicted_value("FEV1", 45, "male", 175), "FEV1", 45, "male", 175
    ) == pytest.approx(0.0, abs=1e-9)
    assert l and m and s  # the parameters of the distribution, for the reader


def test_the_table_has_a_row_for_every_quarter_year_from_three_to_ninety_five():
    from clinical.pft_reference import _table

    table = _table()
    for parameter in ("FEV1", "FVC", "FEV1FVC"):
        for sex in ("male", "female"):
            ages, rows = table[(parameter, sex)]
            assert len(ages) == len(rows) == 369
            assert ages[0] == 3.0
            assert ages[-1] == 95.0
            # The step is a quarter of a year and the spline is
            # continuous, so the value at a knot is the same whether it
            # is read from that knot or interpolated from the one
            # before it.
            for index in range(len(rows) - 1):
                for kind in ("m", "s", "l"):
                    upper = getattr(rows[index], kind)[1]
                    lower = getattr(rows[index + 1], kind)[0]
                    assert upper == pytest.approx(lower, abs=1e-6)
