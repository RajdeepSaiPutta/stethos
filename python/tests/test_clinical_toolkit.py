"""Tests for the clinical tools of ``python/clinical/toolkit.py``.

These are calculators, not models, so the tests hold them to the
published rule: the arithmetic, the band, and the refusal to answer
when a value was not measured. A tool that guesses a missing value is
worse than a tool that says it needs one.

    cd python && python3 -m pytest -q tests/test_clinical_toolkit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clinical import compute, registry  # noqa: E402

TOOL_IDS = {
    "acid_base_solver",
    "smoking_history",
    "cockcroft_gault",
    "ckd_epi_2021",
    "volume_doubling_time",
    "ct_cardiac_ratios",
    "lus_bline_score",
    "mdr_classification",
    "cpap_adherence",
}


def test_every_tool_is_in_the_registry_with_its_citation():
    listed = {item["id"] for item in registry()}
    assert TOOL_IDS <= listed
    for tool_id in TOOL_IDS:
        spec = next(item for item in registry() if item["id"] == tool_id)
        assert spec["citation"].strip()
        assert spec["inputs"], f"{tool_id} has no form"


def test_every_tool_refuses_a_missing_required_value():
    cases = {
        "acid_base_solver": {
            "ph": 7.35,
            "paco2_mmhg": 40,
            "hco3_mmol_l": 24,
            "sodium_mmol_l": 140,
        },
        "smoking_history": {
            "cigarettes_per_day": 10,
            "years_smoking": 10,
        },
        "cockcroft_gault": {
            "age": 68,
            "weight_kg": 78,
            "sex": "male",
        },
        "ckd_epi_2021": {
            "creatinine_mg_dl": 1.0,
            "age": 68,
        },
        "volume_doubling_time": {
            "baseline_volume_mm3": 100,
            "followup_volume_mm3": 120,
        },
        "ct_cardiac_ratios": {
            "rv_diameter_mm": 40,
            "lv_diameter_mm": 40,
            "pa_diameter_mm": 30,
        },
        "lus_bline_score": {f"b_lines_zone{index}": 0 for index in range(1, 8)},
        "mdr_classification": {"categories_tested": 6},
        "cpap_adherence": {"nights_used": 30},
    }
    for tool_id, inputs in cases.items():
        with pytest.raises(ValueError):
            compute(tool_id, inputs)


# ---------------------------------------------------------------------------
# acid-base
# ---------------------------------------------------------------------------


def test_winters_formula_and_the_anion_gap():
    result = compute("acid_base_solver", {
        "ph": 7.28,
        "paco2_mmhg": 32,
        "hco3_mmol_l": 15,
        "sodium_mmol_l": 140,
        "chloride_mmol_l": 102,
        "albumin_g_dl": 3.5,
        "pao2_mmhg": 70,
        "fio2": 0.21,
    })
    # Winter's formula: 0.7 x 15 + 20 = 30.5 mmHg
    assert result["winter_expected_paco2"] == pytest.approx(30.5, abs=0.1)
    # The measured gap is 140 - (102 + 15) = 23, corrected for the albumin
    # by 2.5 x (4 - 3.5) = 1.25.
    assert result["anion_gap"] == pytest.approx(24.25, abs=0.1)
    # The delta ratio uses the measured gap: (24 - 15) / (23 - 12) = 0.82
    assert result["delta_ratio"] == pytest.approx(0.82, abs=0.02)
    assert result["band"] == "metabolic acidosis"


def test_the_a_a_gradient_uses_the_alveolar_equation():
    result = compute("acid_base_solver", {
        "ph": 7.40,
        "paco2_mmhg": 40,
        "hco3_mmol_l": 24,
        "sodium_mmol_l": 140,
        "chloride_mmol_l": 102,
        "pao2_mmhg": 90,
        "fio2": 0.21,
        "barometric_pressure_mmhg": 760,
    })
    # PAO2 = 0.21 x (760 - 47) - 40 / 0.8 = 149.73 - 50 = 99.73 mmHg
    assert result["a_a_gradient"] == pytest.approx(9.7, abs=0.2)


def test_a_normal_blood_gas_reports_no_disorder():
    result = compute("acid_base_solver", {
        "ph": 7.40,
        "paco2_mmhg": 40,
        "hco3_mmol_l": 24,
        "sodium_mmol_l": 140,
        "chloride_mmol_l": 102,
    })
    assert result["band"] == "no acid-base disorder"
    assert result["delta_ratio"] is None


# ---------------------------------------------------------------------------
# smoking
# ---------------------------------------------------------------------------


def test_the_fagerstrom_score_and_the_pack_years():
    result = compute("smoking_history", {
        "cigarettes_per_day": 20,
        "years_smoking": 30,
        "time_to_first_cigarette": "5 or less",
        "smoke_more_often_now": True,
        "hardest_to_give_up": True,
        "smoke_when_ill": False,
    })
    # 3 (within five minutes) + 1 (11 to 20 a day) + 1 + 1 = 6
    assert result["score"] == 6
    assert result["band"] == "moderate dependence"
    assert result["pack_years"] == pytest.approx(600.0, abs=0.1)


def test_the_fagerstrom_bands():
    def points(**overrides):
        inputs = {
            "cigarettes_per_day": 5,
            "years_smoking": 1,
            "time_to_first_cigarette": "more than 60",
            "smoke_more_often_now": False,
            "hardest_to_give_up": False,
            "smoke_when_ill": False,
        }
        inputs.update(overrides)
        return compute("smoking_history", inputs)

    assert points()["band"] == "very low dependence"
    assert points(time_to_first_cigarette="31 to 60")["band"] == "very low dependence"
    assert points(cigarettes_per_day=20)["band"] == "very low dependence"
    assert points(
        cigarettes_per_day=20, time_to_first_cigarette="31 to 60",
        smoke_more_often_now=True,
    )["band"] == "low dependence"
    assert points(
        cigarettes_per_day=30, time_to_first_cigarette="6 to 30",
        smoke_more_often_now=True,
    )["band"] == "moderate dependence"
    assert points(
        cigarettes_per_day=40, time_to_first_cigarette="5 or less",
        smoke_when_ill=True,
    )["band"] == "high dependence"


# ---------------------------------------------------------------------------
# renal function
# ---------------------------------------------------------------------------


def test_the_cockcroft_gault_clearance():
    result = compute("cockcroft_gault", {
        "age": 68,
        "weight_kg": 78,
        "sex": "male",
        "creatinine_mg_dl": 1.1,
    })
    # ((140 - 68) x 78) / (72 x 1.1) = 70.9 mL/min
    assert result["score"] == pytest.approx(70.9, abs=0.1)


def test_the_cockcroft_gault_uses_the_female_factor():
    result = compute("cockcroft_gault", {
        "age": 68,
        "weight_kg": 78,
        "sex": "female",
        "creatinine_mg_dl": 1.1,
    })
    assert result["score"] == pytest.approx(60.3, abs=0.1)


def test_the_2021_ckd_epi_equation_and_its_stage():
    result = compute("ckd_epi_2021", {
        "creatinine_mg_dl": 1.1,
        "age": 68,
        "sex": "male",
    })
    # 142 x min(1.1/0.9, 1)^-0.302 x max(1.1/0.9, 1)^-1.200 x 0.9938^68
    assert result["score"] == pytest.approx(73.1, abs=0.3)
    assert result["band"] == "eGFR G2"


def test_the_ckd_stages_follow_the_thresholds():
    def stage(creatinine):
        return compute("ckd_epi_2021", {
            "creatinine_mg_dl": creatinine,
            "age": 60,
            "sex": "male",
        })["band"]

    assert stage(0.9) == "eGFR G1"
    assert stage(1.2) == "eGFR G2"
    assert stage(1.6) == "eGFR G3a"
    assert stage(2.1) == "eGFR G3b"
    assert stage(3.5) == "eGFR G4"
    assert stage(6.0) == "eGFR G5"


# ---------------------------------------------------------------------------
# imaging
# ---------------------------------------------------------------------------


def test_the_volume_doubling_time():
    result = compute("volume_doubling_time", {
        "baseline_volume_mm3": 100,
        "followup_volume_mm3": 141,
        "interval_days": 180,
    })
    # ln(2) x 180 / ln(1.41) = 363 days
    assert result["score"] == pytest.approx(363.1, abs=1.0)
    assert result["band"] == "the volume grew"


def test_a_volume_that_did_not_change_has_no_doubling_time():
    result = compute("volume_doubling_time", {
        "baseline_volume_mm3": 100,
        "followup_volume_mm3": 100,
        "interval_days": 180,
    })
    assert result["score"] is None
    assert result["band"] == "no change"


def test_a_shrinking_volume_reports_the_negative_doubling_time():
    result = compute("volume_doubling_time", {
        "baseline_volume_mm3": 200,
        "followup_volume_mm3": 100,
        "interval_days": 180,
    })
    assert result["score"] == pytest.approx(-180.0, abs=0.5)
    assert result["band"] == "the volume shrank"


def test_the_cardiac_ratios():
    result = compute("ct_cardiac_ratios", {
        "rv_diameter_mm": 42,
        "lv_diameter_mm": 38,
        "pa_diameter_mm": 32,
        "aorta_diameter_mm": 30,
    })
    assert result["rv_lv_ratio"] == pytest.approx(1.11, abs=0.01)
    assert result["pa_aorta_ratio"] == pytest.approx(1.07, abs=0.01)
    assert "at least as wide" in result["band"]


def test_a_narrow_right_ventricle_is_reported_as_such():
    result = compute("ct_cardiac_ratios", {
        "rv_diameter_mm": 30,
        "lv_diameter_mm": 42,
        "pa_diameter_mm": 26,
        "aorta_diameter_mm": 30,
    })
    assert result["rv_lv_ratio"] == pytest.approx(0.71, abs=0.01)
    assert "narrower" in result["band"]


# ---------------------------------------------------------------------------
# lung ultrasound
# ---------------------------------------------------------------------------


def test_the_b_line_score_caps_a_zone_at_three_points():
    inputs = {f"b_lines_zone{index}": 0 for index in range(1, 9)}
    inputs["b_lines_zone1"] = 7
    inputs["b_lines_zone5"] = 3
    result = compute("lus_bline_score", inputs)
    # Zone 1 counts three points even though seven B-lines were seen.
    assert result["score"] == 6
    assert result["band"] == "interstitial syndrome"


def test_no_b_line_is_no_interstitial_syndrome():
    inputs = {f"b_lines_zone{index}": 0 for index in range(1, 9)}
    result = compute("lus_bline_score", inputs)
    assert result["score"] == 0
    assert result["band"] == "no interstitial syndrome"


# ---------------------------------------------------------------------------
# infection
# ---------------------------------------------------------------------------


def test_the_mdr_definitions():
    def classify(**overrides):
        inputs = {
            "categories_tested": 8,
            "categories_non_susceptible": 7,
            "non_susceptible_carbapenems": False,
            "non_susceptible_cephalosporins": False,
            "non_susceptible_fluoroquinolones": False,
            "non_susceptible_to_every_agent": False,
        }
        inputs.update(overrides)
        return compute("mdr_classification", inputs)["band"]

    # All but two of the categories means six of eight.
    assert classify(categories_non_susceptible=5) == "not multidrug-resistant"
    assert classify(categories_non_susceptible=6) == "multidrug-resistant (MDR)"
    assert classify(
        categories_non_susceptible=6,
        non_susceptible_carbapenems=True,
        non_susceptible_cephalosporins=True,
        non_susceptible_fluoroquinolones=True,
    ) == "extensively drug-resistant (XDR)"
    assert classify(
        categories_non_susceptible=8,
        non_susceptible_carbapenems=True,
        non_susceptible_cephalosporins=True,
        non_susceptible_fluoroquinolones=True,
        non_susceptible_to_every_agent=True,
    ) == "pan-drug-resistant (PDR)"


def test_more_non_susceptible_categories_than_tested_is_refused():
    with pytest.raises(ValueError):
        compute("mdr_classification", {
            "categories_tested": 5,
            "categories_non_susceptible": 6,
        })


# ---------------------------------------------------------------------------
# sleep
# ---------------------------------------------------------------------------


def test_the_cpap_adherence_criterion():
    adherent = compute("cpap_adherence", {
        "nights_used": 30,
        "nights_over_4_hours": 21,
        "average_hours_per_night": 5.0,
        "ahi": 2.0,
    })
    assert adherent["band"] == "adherent"
    assert adherent["score"] == pytest.approx(70.0, abs=0.1)

    not_adherent = compute("cpap_adherence", {
        "nights_used": 30,
        "nights_over_4_hours": 20,
        "average_hours_per_night": 5.0,
        "ahi": 2.0,
    })
    assert not_adherent["band"] == "not adherent"


def test_more_nights_with_use_than_nights_used_is_refused():
    with pytest.raises(ValueError):
        compute("cpap_adherence", {
            "nights_used": 10,
            "nights_over_4_hours": 11,
            "average_hours_per_night": 5.0,
            "ahi": 2.0,
        })
