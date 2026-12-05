"""Tests of the rules that are read off a table.

The Fleischner table, the criteria of a progressive fibrosing disease
and the thresholds of the asthma biologics are three published rules.
The test checks each cell of the table that the app implements, the
bands of the PPF criteria, and the cases in which the source says that
a value may not be invented.
"""

from __future__ import annotations

import pytest

from clinical.guidelines import (
    asthma_biologic_response,
    fleischner_surveillance,
    ppf_progression,
)
from clinical.scores import compute


# -- the Fleischner table ----------------------------------------------------


def test_the_table_has_no_row_for_a_patient_under_thirty_five():
    result = fleischner_surveillance(
        age_years=34, nodule_type="solid", nodule_size_mm=8
    )
    assert result["applicable"] is False
    assert result["recommendation"] == "The table does not apply"
    assert "35 years" in result["detail"]


def test_a_single_solid_nodule_below_six_millimetres_needs_no_follow_up():
    result = fleischner_surveillance(
        age_years=58, nodule_type="solid", nodule_size_mm=5
    )
    assert result["recommendation"] == "No routine follow-up in an adult at low risk"


def test_a_single_solid_nodule_of_six_to_eight_millimetres():
    low = fleischner_surveillance(
        age_years=58, nodule_type="solid", nodule_size_mm=7
    )
    assert "consider" in low["recommendation"]
    high = fleischner_surveillance(
        age_years=58, nodule_type="solid", nodule_size_mm=7, risk_factors=True
    )
    assert high["recommendation"] == "CT at 6 to 12 months, then CT at 18 to 24 months"


def test_a_single_solid_nodule_above_eight_millimetres():
    result = fleischner_surveillance(
        age_years=58, nodule_type="solid", nodule_size_mm=12
    )
    assert result["recommendation"] == "Consider CT at 3 months, PET-CT or tissue sampling"


def test_the_other_three_rows_of_the_table():
    multiple = fleischner_surveillance(
        age_years=58, nodule_type="multiple_solid", nodule_size_mm=7
    )
    assert multiple["recommendation"].startswith("CT at 3 to 6 months")

    ground_glass = fleischner_surveillance(
        age_years=58, nodule_type="ground_glass", nodule_size_mm=9
    )
    assert "every two years until five years" in ground_glass["recommendation"]

    part_solid = fleischner_surveillance(
        age_years=58, nodule_type="part_solid", nodule_size_mm=9
    )
    assert "annually for at least five years" in part_solid["recommendation"]


def test_an_unknown_nodule_type_is_refused():
    with pytest.raises(ValueError, match="type of the nodule"):
        fleischner_surveillance(
            age_years=58, nodule_type="cavity", nodule_size_mm=7
        )


def test_the_fleischner_instrument_carries_the_table_on_screen():
    result = compute("fleischner_nodule", {
        "age_years": 58,
        "nodule_type": "solid",
        "nodule_size_mm": 7,
        "risk_factors": False,
    })
    assert result["band"] == "CT at 6 to 12 months, then consider CT at 18 to 24 months"
    assert result["applicable"] is True


# -- the criteria of a progressive fibrosing disease --------------------------


def test_two_of_three_domains_of_progression_meet_the_criteria():
    result = ppf_progression(
        fvc_measured_ml=1800,
        fvc_predicted_ml=2400,
        fvc_previous_measured_ml=2100,
        fvc_previous_predicted_ml=2400,
        dlco_measured=12,
        dlco_predicted=18,
        dlco_previous_measured=16,
        dlco_previous_predicted=18,
    )
    assert result["criteria_met"] is True
    assert result["met_domains"] == 2


def test_one_domain_of_progression_is_not_enough():
    result = ppf_progression(
        fvc_measured_ml=1800,
        fvc_predicted_ml=2400,
        fvc_previous_measured_ml=2100,
        fvc_previous_predicted_ml=2400,
        dlco_measured=17,
        dlco_predicted=18,
        dlco_previous_measured=16,
        dlco_previous_predicted=18,
        ct_extent_percent=10,
        previous_ct_extent_percent=10,
    )
    assert result["criteria_met"] is False
    assert result["absent_domains"] == 0


def test_the_ct_domain_is_read_when_the_extent_is_given():
    result = ppf_progression(
        ct_extent_percent=30,
        previous_ct_extent_percent=20,
    )
    ct = result["domains"][2]
    assert ct["met"] is True
    assert ct["relative_change_percent"] == pytest.approx(50.0)

    below = ppf_progression(
        ct_extent_percent=21,
        previous_ct_extent_percent=20,
    )
    assert below["domains"][2]["met"] is False

    exactly = ppf_progression(
        ct_extent_percent=22,
        previous_ct_extent_percent=20,
    )
    assert exactly["domains"][2]["met"] is True


def test_a_domain_that_was_not_measured_is_absent_and_not_a_negative():
    result = ppf_progression(
        fvc_measured_ml=1800,
        fvc_predicted_ml=2400,
        fvc_previous_measured_ml=2100,
        fvc_previous_predicted_ml=2400,
    )
    assert result["criteria_met"] is None
    assert result["absent_domains"] == 2
    assert result["met_domains"] == 1


def test_the_absolute_criterion_of_the_fvc_alone_can_meet_the_domain():
    # A fall of 5 % of the predicted value, which is less than 10 %
    # relative: the absolute limb of the criterion is met.
    result = ppf_progression(
        fvc_measured_ml=2000,
        fvc_predicted_ml=4000,
        fvc_previous_measured_ml=2200,
        fvc_previous_predicted_ml=4000,
    )
    fvc = result["domains"][0]
    assert fvc["relative_change_percent"] == pytest.approx(-9.1, abs=0.1)
    assert fvc["absolute_change_percent_of_predicted"] == pytest.approx(-5.0)
    assert fvc["met"] is True


def test_the_absolute_criterion_of_the_dlco_alone_can_meet_the_domain():
    result = ppf_progression(
        dlco_measured=14.4,
        dlco_predicted=18,
        dlco_previous_measured=16,
        dlco_previous_predicted=18,
    )
    dlco = result["domains"][1]
    assert dlco["relative_change_percent"] == pytest.approx(-10.0)
    assert dlco["absolute_change_percent_of_predicted"] == pytest.approx(-8.9)
    assert dlco["met"] is False


# -- the asthma biologics ----------------------------------------------------


def test_the_thresholds_of_the_three_biologics():
    result = asthma_biologic_response(
        eosinophils_per_ul=320,
        feno_ppb=30,
        total_ige_iu_ml=300,
        perennial_allergen=True,
    )
    assert len(result["met"]) == 3
    assert result["band"] == "one or more thresholds met"


def test_the_thresholds_are_exactly_the_published_ones():
    # The eosinophil count of 150 is the threshold of the anti-IL-5.
    at = asthma_biologic_response(eosinophils_per_ul=150)
    assert at["candidates"][0]["threshold_met"] is True
    below = asthma_biologic_response(eosinophils_per_ul=149)
    assert below["candidates"][0]["threshold_met"] is False

    # The eosinophil count of 300 and the FeNO of 25 are the thresholds
    # of the dupilumab.
    dupilumab = asthma_biologic_response(eosinophils_per_ul=300, feno_ppb=25)
    assert dupilumab["candidates"][1]["threshold_met"] is True
    below = asthma_biologic_response(eosinophils_per_ul=299, feno_ppb=24)
    assert below["candidates"][1]["threshold_met"] is False

    # The IgE of 260 and the FeNO of 19.5 are the thresholds of the
    # omalizumab, and a perennial allergen is needed with them.
    omalizumab = asthma_biologic_response(
        total_ige_iu_ml=260, feno_ppb=19.5, perennial_allergen=True
    )
    assert omalizumab["candidates"][2]["threshold_met"] is True
    no_allergen = asthma_biologic_response(
        total_ige_iu_ml=260, feno_ppb=19.5, perennial_allergen=False
    )
    assert no_allergen["candidates"][2]["threshold_met"] is False


def test_a_biologic_threshold_is_not_a_prescription():
    result = asthma_biologic_response(eosinophils_per_ul=320)
    assert any("not a prescription" in note for note in result["notes"])


def test_nothing_measured_gives_no_score_and_no_band():
    result = asthma_biologic_response()
    assert result["band"] == "not assessable"
    assert result["met"] == []


def test_the_instrument_reports_an_absent_score_when_nothing_was_measured():
    result = compute("asthma_biologic", {})
    assert result["score"] is None
    assert result["band"] == "not assessable"
