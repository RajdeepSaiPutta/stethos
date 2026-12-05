"""Tests of the reference values of the lung function tests.

Every one of these rules reads a published look-up table, so the test
checks the arithmetic and the limits of the tables, not a snapshot of
whatever the code happened to compute:

* the numbers agree with an independent transcription of the same
  tables (that check is in ``test_pft_reference_tables.py``);
* the lower and the upper limit of normal are the fifth and the
  ninety-fifth percentile of the distribution;
* the z-score of a measurement is the distance from the predicted
  value in standard deviations;
* the haemoglobin adjustment of the ATS/ERS 2017 standard is applied to
  the **predicted** value and not to the measurement;
* a value that was not measured is absent, and it is not a part of
  the bronchodilator criterion;
* a person outside the population or the age range of a table is
  refused rather than extrapolated.
"""

from __future__ import annotations

import math

import pytest

from clinical.pft_references import (
    ATS_ERS_DLCO_CITATION,
    BDR_CITATION,
    GLI_2017_CITATION,
    GLI_2021_CITATION,
    GLI_GLOBAL_2022_CITATION,
    GOLD_2025_CITATION,
    HANKINSON_1999_CITATION,
    ReferenceError_,
    bronchodilator_response,
    dlco_reference,
    flow_reference,
    gold_grade,
    lung_volume_reference,
    race_neutral_spirometry,
)


# -- the diffusion capacity ---------------------------------------------------


def test_the_dlco_values_agree_with_the_published_tables():
    """The GLI-2017 values of a man of 45 years and 175 cm.

    The same table is read by an independent transcription in
    ``test_pft_reference_tables.py``; these numbers are the ones that
    transcription gives.
    """
    result = dlco_reference(45, "male", 175)
    values = result["values"]

    assert result["equations"] == "GLI-2017"
    assert result["citation"] == GLI_2017_CITATION
    assert values["DLCO"]["unit"] == "mL/min/mmHg"
    assert values["TLCO"]["unit"] == "mmol/min/kPa"
    assert values["KCO_trad"]["unit"] == "mL/min/mmHg/L"
    assert values["VA"]["unit"] == "L"

    assert values["DLCO"]["predicted"] == pytest.approx(29.2947, rel=1e-4)
    assert values["KCO_trad"]["predicted"] == pytest.approx(4.6089, rel=1e-4)
    assert values["VA"]["predicted"] == pytest.approx(6.4013, rel=1e-4)


def test_the_limits_of_normal_are_the_fifth_and_the_ninety_fifth_percentile():
    result = dlco_reference(45, "male", 175)
    entry = result["values"]["DLCO"]

    # The distribution is log-normal with the L, the M and the S of the
    # table, so the fifth percentile is M (1 + z L S) ** (1 / L).
    from clinical.pft_tables import gli_2017_table

    skewness, median, variation = gli_2017_table().lms("DLCO", "male", 45, 175)
    expected_lower = median * (1 + skewness * variation * -1.6448536269514722) ** (1 / skewness)
    expected_upper = median * (1 + skewness * variation * 1.6448536269514722) ** (1 / skewness)

    assert entry["predicted"] == pytest.approx(median)
    assert entry["lower_limit_of_normal"] == pytest.approx(expected_lower)
    assert entry["upper_limit_of_normal"] == pytest.approx(expected_upper)


def test_the_z_score_of_a_measurement_is_its_distance_from_the_predicted_value():
    result = dlco_reference(45, "male", 175, dlco_measured=17.5)
    entry = result["values"]["DLCO"]

    assert entry["measured"] == 17.5
    assert entry["percent_predicted"] == pytest.approx(
        17.5 / entry["predicted"] * 100
    )
    assert entry["z_score"] < -1.6448536269514722
    assert entry["below_lower_limit_of_normal"] is True
    assert entry["above_upper_limit_of_normal"] is False


def test_the_haemoglobin_adjustment_is_applied_to_the_predicted_value():
    """Equation 31 of the ATS/ERS 2017 standard, for a male."""
    result = dlco_reference(45, "male", 175, dlco_measured=17.5, haemoglobin_g_dl=14.8)
    predicted = result["values"]["DLCO"]["predicted"]
    factor = 1.7 * 14.8 / (10.22 + 14.8)

    adjusted = result["haemoglobin_adjusted"]
    assert adjusted is not None
    assert adjusted["factor"] == pytest.approx(factor)
    assert adjusted["predicted"] == pytest.approx(predicted * factor)
    assert "10.22" in adjusted["equation"]

    # The measurement itself is not corrected.
    assert result["values"]["DLCO"]["measured"] == 17.5


def test_the_haemoglobin_of_a_woman_uses_the_other_equation():
    """Equation 32 of the standard: 9.38 in the denominator."""
    result = dlco_reference(45, "female", 160, haemoglobin_g_dl=12.5)
    adjusted = result["haemoglobin_adjusted"]

    assert adjusted is not None
    assert adjusted["factor"] == pytest.approx(1.7 * 12.5 / (9.38 + 12.5))
    assert "9.38" in adjusted["equation"]


def test_a_child_under_fifteen_uses_the_equation_of_the_female():
    result = dlco_reference(12, "male", 145, haemoglobin_g_dl=13.0)
    adjusted = result["haemoglobin_adjusted"]

    assert adjusted is not None
    assert adjusted["factor"] == pytest.approx(1.7 * 13.0 / (9.38 + 13.0))


def test_an_unknown_haemoglobin_leaves_the_predicted_value_alone():
    result = dlco_reference(45, "male", 175)

    assert result["haemoglobin_adjusted"] is None
    assert any("not given" in note for note in result["notes"])
    assert ATS_ERS_DLCO_CITATION in " ".join(result["notes"]) + result["measurement_standard"]


def test_a_person_outside_the_table_is_refused():
    with pytest.raises(ReferenceError_):
        dlco_reference(4, "male", 175)
    with pytest.raises(ReferenceError_):
        dlco_reference(95, "male", 175)
    with pytest.raises(ReferenceError_):
        dlco_reference(45, "other", 175)


# -- the static lung volumes --------------------------------------------------


def test_the_lung_volume_values_agree_with_the_published_tables():
    result = lung_volume_reference(45, "male", 175)
    values = result["values"]

    assert result["equations"] == "GLI-2021"
    assert result["citation"] == GLI_2021_CITATION
    assert values["TLC"]["predicted"] == pytest.approx(6.934, rel=1e-3)
    assert values["RV"]["predicted"] == pytest.approx(1.651, rel=1e-3)
    assert values["RV_TLC"]["predicted"] == pytest.approx(23.631, rel=1e-3)
    assert values["FRC"]["unit"] == "L"


def test_the_ratio_of_the_residual_volume_is_a_percentage_and_not_a_fraction():
    result = lung_volume_reference(45, "male", 175)
    ratio = result["values"]["RV_TLC"]

    assert ratio["unit"] == "%"
    assert 10 < ratio["predicted"] < 50


def test_a_measured_ratio_of_the_residual_volume_is_read_as_a_percentage():
    result = lung_volume_reference(
        45, "male", 175, measured={"RV_TLC": 45.0}
    )
    ratio = result["values"]["RV_TLC"]

    assert ratio["measured"] == 45.0
    assert ratio["z_score"] > 0
    assert ratio["above_upper_limit_of_normal"] is True


def test_the_lung_volumes_stop_at_eighty_years():
    with pytest.raises(ReferenceError_):
        lung_volume_reference(81, "male", 175)
    with pytest.raises(ReferenceError_):
        lung_volume_reference(4, "male", 175)


# -- the race-neutral spirometry ----------------------------------------------


def test_the_race_neutral_values_agree_with_the_published_tables():
    result = race_neutral_spirometry(45, "male", 175)
    values = result["values"]

    assert result["equations"] == "GLI global (2022)"
    assert result["citation"] == GLI_GLOBAL_2022_CITATION
    assert values["FEV1"]["predicted"] == pytest.approx(3.7132, rel=1e-3)
    assert values["FVC"]["predicted"] == pytest.approx(4.5879, rel=1e-3)
    assert values["FEV1FVC"]["predicted"] == pytest.approx(0.8056, rel=1e-3)


def test_the_race_neutral_ratio_is_a_fraction_and_not_a_percentage():
    result = race_neutral_spirometry(45, "male", 175)
    ratio = result["values"]["FEV1FVC"]

    assert ratio["unit"] == "ratio"
    assert 0 < ratio["predicted"] < 1


def test_the_race_neutral_equations_cover_three_to_ninety_five_years():
    race_neutral_spirometry(3, "female", 100)
    race_neutral_spirometry(95, "male", 180)

    with pytest.raises(ReferenceError_):
        race_neutral_spirometry(2.9, "female", 100)
    with pytest.raises(ReferenceError_):
        race_neutral_spirometry(95.1, "male", 180)


def test_the_race_neutral_equations_are_an_alternative_and_not_a_replacement():
    result = race_neutral_spirometry(45, "male", 175)
    assert any("alternative" in note for note in result["notes"])
    assert any("do not formally" in note for note in result["notes"])


# -- the peak flow and the FEF25-75 -------------------------------------------


def test_the_flow_values_agree_with_the_published_tables():
    result = flow_reference(45, "male", 175)
    values = result["values"]

    assert result["equations"] == "Hankinson 1999"
    assert result["citation"] == HANKINSON_1999_CITATION
    assert values["PEF"]["unit"] == "L/s"
    assert values["PEF"]["predicted"] == pytest.approx(9.785, rel=1e-3)
    assert values["FEF25_75"]["predicted"] == pytest.approx(3.621, rel=1e-3)


def test_a_height_outside_the_range_of_the_table_is_refused():
    """A child of the table of 1999 is not 100 cm tall."""
    with pytest.raises(ReferenceError_):
        flow_reference(8, "female", 100, ethnicity="caucasian")

    with pytest.raises(ReferenceError_):
        flow_reference(45, "male", 200, ethnicity="caucasian")


def test_the_age_group_of_the_table_depends_on_the_sex():
    """A boy is a child up to 19 years and a girl up to 17 years."""
    assert flow_reference(18, "male", 160)["age_group"] == "child"
    assert flow_reference(20, "male", 160)["age_group"] == "adult"
    assert flow_reference(16, "female", 160)["age_group"] == "child"
    assert flow_reference(18, "female", 160)["age_group"] == "adult"


def test_the_tables_of_1999_cover_eight_to_eighty_years():
    with pytest.raises(ReferenceError_):
        flow_reference(7.9, "male", 130)
    with pytest.raises(ReferenceError_):
        flow_reference(80.1, "male", 170)


def test_an_ethnic_group_the_tables_do_not_know_is_refused():
    with pytest.raises(ReferenceError_):
        flow_reference(45, "male", 175, ethnicity="asian")


def test_the_upper_limit_of_normal_is_the_mirror_of_the_lower_one():
    result = flow_reference(45, "male", 175)
    peak = result["values"]["PEF"]

    assert peak["upper_limit_of_normal"] == pytest.approx(
        2 * peak["predicted"] - peak["lower_limit_of_normal"]
    )


# -- the bronchodilator response ----------------------------------------------


def test_the_criterion_is_more_than_ten_percent_of_the_predicted_value():
    positive = bronchodilator_response(
        pre_fev1_l=2.0, post_fev1_l=2.21, fev1_predicted_l=2.0
    )
    assert positive["criterion_met"] is True
    assert positive["band"] == "positive"

    exactly_ten = bronchodilator_response(
        pre_fev1_l=2.0, post_fev1_l=2.2, fev1_predicted_l=2.0
    )
    assert exactly_ten["criterion_met"] is False

    negative = bronchodilator_response(
        pre_fev1_l=2.0, post_fev1_l=2.15, fev1_predicted_l=2.0
    )
    assert negative["criterion_met"] is False


def test_the_criterion_is_against_the_predicted_value_and_not_the_baseline():
    """A change of 12 % of the baseline can be 6 % of the predicted value."""
    result = bronchodilator_response(
        pre_fev1_l=2.0, post_fev1_l=2.24, fev1_predicted_l=4.0
    )
    assert result["criterion_met"] is False
    assert result["components"][0]["percent_of_predicted"] == pytest.approx(6.0)


def test_the_criterion_is_met_by_the_fvc_alone():
    result = bronchodilator_response(
        pre_fev1_l=2.0, post_fev1_l=2.05, fev1_predicted_l=2.0,
        pre_fvc_l=3.0, post_fvc_l=3.4, fvc_predicted_l=3.0,
    )
    assert result["criterion_met"] is True
    assert result["components"][1]["label"] == "FVC"


def test_an_unmeasured_fvc_is_absent_and_is_not_a_part_of_the_criterion():
    result = bronchodilator_response(
        pre_fev1_l=2.0, post_fev1_l=2.05, fev1_predicted_l=2.0,
    )
    fvc = result["components"][1]

    assert fvc["label"] == "FVC"
    assert fvc["change_l"] is None
    assert fvc["percent_of_predicted"] is None
    assert fvc["criterion_met"] is None
    assert result["criterion_met"] is False


def test_the_bronchodilator_rule_names_its_standard():
    assert "2022" in BDR_CITATION
    assert "2101499" in BDR_CITATION


# -- the grade of the airflow limitation ---------------------------------------


def test_the_gold_grade_is_read_from_the_post_bronchodilator_fev1():
    assert gold_grade(85)["band"] == "GOLD 1"
    assert gold_grade(80)["band"] == "GOLD 1"
    assert gold_grade(79.9)["band"] == "GOLD 2"
    assert gold_grade(50)["band"] == "GOLD 2"
    assert gold_grade(49.9)["band"] == "GOLD 3"
    assert gold_grade(30)["band"] == "GOLD 3"
    assert gold_grade(29.9)["band"] == "GOLD 4"


def test_the_gold_grade_reports_the_obstruction_of_the_ratio():
    obstructed = gold_grade(45, 52)
    assert any("below 0.70" in note for note in obstructed["notes"])

    not_obstructed = gold_grade(95, 78)
    assert any("0.70 or above" in note for note in not_obstructed["notes"])


def test_the_gold_citation_is_the_report_of_2025():
    assert "2025" in GOLD_2025_CITATION
    assert "Figure 2.8" in GOLD_2025_CITATION
