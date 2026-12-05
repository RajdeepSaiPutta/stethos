"""Tests of the rules of the intensive care.

Every rule in ``clinical.critical_care`` is a published one, so the
test checks the arithmetic at the numbers the source uses and not a
snapshot of whatever the code happened to compute. It also checks the
cases where the source is explicit that a value may not be invented.
"""

from __future__ import annotations

import pytest

from clinical.critical_care import (
    ardsnet_tidal_volume,
    berlin_ards,
    driving_pressure,
    ltot_eligibility,
    predicted_body_weight,
    rapid_score,
    rox_index,
    static_compliance,
)
from clinical.scores import compute


# -- the predicted body weight -----------------------------------------------


def test_predicted_body_weight_of_the_ardsnet_formula():
    # Men: 50 + 0.91 x (height in cm - 152.4).
    assert predicted_body_weight(175, "male") == pytest.approx(70.566)
    # Women: 45.5 + 0.91 x (height in cm - 152.4).
    assert predicted_body_weight(175, "female") == pytest.approx(66.066)
    # The height the formula is written around.
    assert predicted_body_weight(152.4, "male") == pytest.approx(50.0)
    assert predicted_body_weight(152.4, "female") == pytest.approx(45.5)


def test_the_predicted_body_weight_is_not_the_weight_of_the_patient():
    result = compute("pbw_ardsnet", {"height_cm": 175, "sex": "male"})
    assert result["score"] == pytest.approx(70.6)
    assert "not the weight of the patient" in result["detail"]


# -- the low tidal volume ----------------------------------------------------


def test_the_tidal_volume_of_the_protocol_is_six_ml_per_kg():
    result = ardsnet_tidal_volume(70.566, 28)
    assert result["target_ml"] == pytest.approx(423.4, abs=0.1)
    assert result["minimum_ml"] == pytest.approx(282.3, abs=0.1)
    assert result["maximum_ml"] == pytest.approx(564.5, abs=0.1)
    assert result["verdict"] == "within the protocol"


def test_a_plateau_pressure_above_thirty_lowers_the_tidal_volume():
    result = ardsnet_tidal_volume(70.566, 35)
    assert result["verdict"] == "above the plateau pressure limit"
    assert "reduced by 1 mL/kg" in result["detail"]


def test_severe_dyspnoea_allows_seven_ml_per_kg():
    result = ardsnet_tidal_volume(70.566, 28, dyspnoea=True)
    assert result["dyspnoea_maximum_ml"] == pytest.approx(494.0, abs=0.1)
    assert "severe dyspnoea" in result["verdict"]


def test_dyspnoea_does_not_raise_the_volume_above_the_pressure_limit():
    result = ardsnet_tidal_volume(70.566, 32, dyspnoea=True)
    assert result["verdict"] == "above the plateau pressure limit"


# -- the driving pressure and the compliance ---------------------------------


def test_the_driving_pressure_is_the_volume_over_the_compliance():
    result = driving_pressure(420, 30, 8)
    assert result["compliance_ml_cm_h2o"] == pytest.approx(19.1)
    assert result["driving_pressure_cm_h2o"] == pytest.approx(22.0)
    assert result["plateau_minus_peep_cm_h2o"] == pytest.approx(22.0)


def test_the_driving_pressure_needs_a_plateau_above_the_peep():
    with pytest.raises(ValueError, match="plateau pressure"):
        driving_pressure(420, 8, 8)


def test_the_compliance_asks_which_peep_was_used():
    applied = static_compliance(420, 30, 8, total_peep=False)
    total = static_compliance(420, 30, 8, total_peep=True)
    assert applied["compliance_ml_cm_h2o"] == pytest.approx(19.1)
    assert total["compliance_ml_cm_h2o"] == pytest.approx(19.1)
    assert applied["peep_kind"] == "applied"
    assert total["peep_kind"] == "total (end-expiratory hold)"


def test_the_compliance_is_not_computed_when_the_plateau_is_below_the_peep():
    with pytest.raises(ValueError):
        static_compliance(420, 6, 8)


# -- the home oxygen criteria ------------------------------------------------


def test_a_resting_pao2_of_7_3_kpa_or_less_meets_the_first_band():
    result = ltot_eligibility(7.3)
    assert result["eligible"] is True
    assert ltot_eligibility(7.31)["eligible"] is False


def test_the_upper_band_needs_one_more_finding():
    without = ltot_eligibility(7.9)
    assert without["eligible"] is False
    with_oedema = ltot_eligibility(7.9, peripheral_oedema=True)
    assert with_oedema["eligible"] is True


def test_a_haematocrit_of_55_percent_is_the_polycythaemia_of_the_guideline():
    assert ltot_eligibility(7.9, haematocrit_percent=54)["eligible"] is False
    assert ltot_eligibility(7.9, haematocrit_percent=55)["eligible"] is True


def test_an_unstated_stable_state_is_absent_and_not_a_negative():
    result = ltot_eligibility(6.0, stable_copd=None)
    assert result["eligible"] is None
    assert "not stated" in result["detail"]


def test_the_home_oxygen_rule_refuses_a_pao2_that_is_not_possible():
    with pytest.raises(ValueError, match="pao2_kpa"):
        compute("ltot_bts", {
            "pao2_kpa": -1,
            "peripheral_oedema": False,
            "polycythaemia": False,
            "pulmonary_hypertension": False,
            "stable_copd": True,
        })


# -- the RAPID score ---------------------------------------------------------


def test_the_rapid_score_counts_its_five_items():
    result = rapid_score(
        bun_mg_dl=32,
        age_years=64,
        purulence=True,
        chest_source=True,
        not_eating=False,
    )
    assert result["score"] == 4
    assert result["band"] == "medium"


def test_an_unmeasured_item_is_absent_and_not_a_point_of_zero():
    result = rapid_score(bun_mg_dl=32, purulence=True)
    assert result["score"] is None
    assert result["band"] == "not assessable"
    assert result["known_score"] == 2
    assert result["unknown_items"]


def test_the_rapid_bands_are_the_three_of_the_paper():
    def band(bun, age, pus, chest, eating):
        return rapid_score(
            bun_mg_dl=bun,
            age_years=age,
            purulence=pus,
            chest_source=chest,
            not_eating=eating,
        )["band"]

    assert band(10, 40, False, False, False) == "low"
    assert band(40, 70, True, True, True) == "high"
    assert band(40, 40, True, True, False) == "medium"


# -- the ROX index -----------------------------------------------------------


def test_the_rox_index_is_the_saturation_over_the_fio2_over_the_rate():
    result = rox_index(92, 0.40, 26)
    assert result["index"] == pytest.approx(8.85, abs=0.01)


def test_the_rox_index_reads_a_percentage_of_oxygen_or_a_fraction():
    as_percent = rox_index(92, 40, 26)
    as_fraction = rox_index(92, 0.40, 26)
    assert as_percent["index"] == as_fraction["index"]


def test_the_rox_bands_are_the_three_of_the_validation():
    assert rox_index(95, 0.40, 20)["band"] == "low risk of failure"
    assert rox_index(90, 0.60, 35)["band"] == "indeterminate"
    assert rox_index(90, 1.0, 30)["band"] == "high risk of failure"


def test_the_rox_index_refuses_a_saturation_that_is_not_a_percentage():
    with pytest.raises(ValueError, match="percentage"):
        rox_index(0.95, 0.40, 26)


def test_the_rox_index_refuses_an_oxygen_fraction_below_the_air():
    with pytest.raises(ValueError, match="at least 0.21"):
        rox_index(95, 0.10, 26)


# -- the Berlin definition ---------------------------------------------------


def test_the_berlin_bands_are_the_three_of_the_table():
    def band(pf, peep=5):
        return berlin_ards(
            within_one_week=True,
            not_cardiac_failure_or_fluid_overload=True,
            bilateral_opacities=True,
            pao2_fio2_mmhg=pf,
            peep_cm_h2o=peep,
        )["band"]

    assert band(300) == "mild"
    assert band(200.1) == "mild"
    assert band(200) == "moderate"
    assert band(100.1) == "moderate"
    assert band(100) == "severe"
    assert band(50) == "severe"


def test_every_criterion_of_the_berlin_definition_has_to_be_met():
    result = berlin_ards(
        within_one_week=False,
        not_cardiac_failure_or_fluid_overload=True,
        bilateral_opacities=True,
        pao2_fio2_mmhg=150,
        peep_cm_h2o=5,
    )
    assert result["band"] == "does not meet the Berlin definition"
    assert result["meets_definition"] is False
    assert result["severity"] is None


def test_the_berlin_definition_needs_a_peep_of_at_least_five():
    result = berlin_ards(
        within_one_week=True,
        not_cardiac_failure_or_fluid_overload=True,
        bilateral_opacities=True,
        pao2_fio2_mmhg=150,
        peep_cm_h2o=4,
    )
    assert result["band"] == "does not meet the Berlin definition"
    assert "PEEP" in result["detail"]


def test_a_ratio_above_three_hundred_is_not_ards():
    result = berlin_ards(
        within_one_week=True,
        not_cardiac_failure_or_fluid_overload=True,
        bilateral_opacities=True,
        pao2_fio2_mmhg=350,
        peep_cm_h2o=5,
    )
    assert result["band"] == "does not meet the Berlin definition"
    assert result["severity"] is None
