"""Tests of the clinical scores.

Every score is a published rule, so the test checks the arithmetic at
the boundaries the paper defines - not a snapshot of whatever the code
happened to compute. A score that moves its cut-off by one point is a
different score.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clinical import SCORE_IDS, compute, registry, score_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


def sample_inputs(spec):
    """A valid input set for a spec, used to prove every score runs.

    The numbers are taken from the middle of the range that the form
    declares, because the lowest value of a range is not always inside
    the population a reference equation was fitted for.
    """
    values = {}
    for field in spec["inputs"]:
        if field.get("default") is not None:
            values[field["id"]] = field["default"]
        elif field["type"] == "bool":
            values[field["id"]] = False
        elif field["type"] == "choice":
            values[field["id"]] = field["options"][0]["value"]
        else:
            low = field.get("min", 0)
            high = field.get("max", low + 10)
            values[field["id"]] = (low + high) / 2.0
    return values


def test_registry_is_complete_and_unique():
    scores = registry()
    assert len(scores) == len(SCORE_IDS)
    ids = [score["id"] for score in scores]
    assert len(set(ids)) == len(ids)
    for score in scores:
        assert score["name"]
        assert score["category"]
        assert score["citation"]
        assert score["inputs"], score["id"]
        assert "compute" not in score
        for field in score["inputs"]:
            assert field["type"] in ("number", "bool", "choice")
            assert field["label"]
            if field["type"] == "choice":
                assert field["options"]


def test_every_instrument_has_a_placeholder_and_an_expected_result():
    """The count of the instruments cannot drift away from the test data."""
    folder = REPO_ROOT / "test-data" / "clinical-scores"
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    expected = json.loads(
        (folder / "expected-results.json").read_text(encoding="utf-8")
    )["results"]

    assert index["count"] == len(SCORE_IDS)
    assert {item["score_id"] for item in index["instruments"]} == set(SCORE_IDS)
    assert set(expected) == set(SCORE_IDS)

    for score_id in SCORE_IDS:
        placeholder = folder / f"{score_id}.json"
        assert placeholder.exists(), score_id
        data = json.loads(placeholder.read_text(encoding="utf-8"))
        assert data["synthetic"] is True, score_id
        assert data["citation"], score_id
        assert data["inputs"], score_id


def test_every_score_runs_on_a_valid_form():
    for spec in registry():
        result = compute(spec["id"], sample_inputs(spec))
        assert result["available"] is True
        assert result["id"] == spec["id"]
        assert result["band"], spec["id"]
        assert result["detail"], spec["id"]


def test_unknown_score_is_an_error():
    with pytest.raises(KeyError):
        compute("does_not_exist", {})
    with pytest.raises(KeyError):
        score_spec("does_not_exist")


def test_missing_input_is_refused_not_defaulted():
    with pytest.raises(ValueError):
        compute("curb65", {"confusion": True})
    with pytest.raises(ValueError):
        compute("curb65", "not an object")


def test_out_of_range_input_is_refused():
    with pytest.raises(ValueError):
        compute("bode", {
            "bmi": 200, "fev1_percent_predicted": 50,
            "mmrc": 2, "six_minute_walk_m": 300,
        })
    with pytest.raises(ValueError):
        compute("bode", {
            "bmi": 25, "fev1_percent_predicted": 50,
            "mmrc": 7, "six_minute_walk_m": 300,
        })


# -- pneumonia ---------------------------------------------------------------


def test_curb65_bands():
    base = {
        "confusion": False, "urea_gt_7": False, "rr_ge_30": False,
        "hypotension": False, "age_ge_65": False,
    }
    assert compute("curb65", base)["score"] == 0
    assert compute("curb65", base)["band"] == "low"

    two = {**base, "confusion": True, "age_ge_65": True}
    result = compute("curb65", two)
    assert result["score"] == 2
    assert result["band"] == "moderate"

    three = {**two, "rr_ge_30": True}
    assert compute("curb65", three)["band"] == "high"


def test_crb65_has_four_points():
    result = compute("crb65", {
        "confusion": True, "rr_ge_30": True,
        "hypotension": True, "age_ge_65": True,
    })
    assert result["score"] == 4
    assert result["band"] == "high"


# -- COPD --------------------------------------------------------------------


def test_bode_boundaries():
    best = compute("bode", {
        "bmi": 22, "fev1_percent_predicted": 65,
        "mmrc": 1, "six_minute_walk_m": 350,
    })
    assert best["score"] == 0
    assert best["band"] == "Q1"

    worst = compute("bode", {
        "bmi": 21, "fev1_percent_predicted": 35,
        "mmrc": 4, "six_minute_walk_m": 149,
    })
    assert worst["score"] == 10
    assert worst["band"] == "Q4"


def test_bode_scores_each_component_at_its_cut_off():
    result = compute("bode", {
        "bmi": 21, "fev1_percent_predicted": 64,
        "mmrc": 2, "six_minute_walk_m": 349,
    })
    points = {component["label"]: component["points"] for component in result["components"]}
    assert points["BMI ≤ 21 kg/m²"] == 1
    assert points["FEV₁ % predicted"] == 1
    assert points["mMRC dyspnoea"] == 1
    assert points["6-minute walk distance"] == 1


def test_gold_grade_boundaries():
    assert compute("gold_grade", {"fev1_percent_predicted": 80})["band"] == "GOLD 1"
    assert compute("gold_grade", {"fev1_percent_predicted": 79})["band"] == "GOLD 2"
    assert compute("gold_grade", {"fev1_percent_predicted": 50})["band"] == "GOLD 2"
    assert compute("gold_grade", {"fev1_percent_predicted": 49})["band"] == "GOLD 3"
    assert compute("gold_grade", {"fev1_percent_predicted": 30})["band"] == "GOLD 3"
    assert compute("gold_grade", {"fev1_percent_predicted": 29})["band"] == "GOLD 4"


def test_gold_grade_says_when_the_ratio_does_not_meet_the_definition():
    result = compute("gold_grade", {
        "fev1_percent_predicted": 60, "fev1_fvc_ratio_percent": 75,
    })
    assert any("not met" in note for note in result["notes"])


def test_gold_abe_group():
    a = compute("gold_abe", {
        "moderate_exacerbations": 1, "hospitalised_exacerbation": False,
        "cat": 19, "mmrc": 1,
    })
    assert a["band"] == "A"

    b = compute("gold_abe", {
        "moderate_exacerbations": 1, "hospitalised_exacerbation": False,
        "cat": 20, "mmrc": 1,
    })
    assert b["band"] == "B"

    by_mmrc = compute("gold_abe", {
        "moderate_exacerbations": 0, "hospitalised_exacerbation": False,
        "cat": 5, "mmrc": 2,
    })
    assert by_mmrc["band"] == "B"

    e = compute("gold_abe", {
        "moderate_exacerbations": 0, "hospitalised_exacerbation": True,
        "cat": 5, "mmrc": 0,
    })
    assert e["band"] == "E"

    e_two = compute("gold_abe", {
        "moderate_exacerbations": 2, "hospitalised_exacerbation": False,
        "cat": 5, "mmrc": 0,
    })
    assert e_two["band"] == "E"


def test_gold_abe_needs_a_symptom_measure():
    with pytest.raises(ValueError):
        compute("gold_abe", {
            "moderate_exacerbations": 1, "hospitalised_exacerbation": False,
        })


def test_mmrc_descriptors():
    assert "strenuous" in compute("mmrc", {"mmrc": 0})["detail"]
    assert "dressing" in compute("mmrc", {"mmrc": 4})["detail"]


def test_cat_sums_eight_items():
    lowest = {f"cat{index}": 0 for index in range(1, 9)}
    highest = {f"cat{index}": 5 for index in range(1, 9)}
    assert compute("cat", lowest)["score"] == 0
    assert compute("cat", lowest)["band"] == "low"
    assert compute("cat", highest)["score"] == 40
    assert compute("cat", highest)["band"] == "very high"


def test_decaf_score():
    low = compute("decaf", {
        "emrcd": "1-4", "eosinopenia": False, "consolidation": False,
        "acidosis": False, "atrial_fibrillation": False,
    })
    assert low["score"] == 0
    assert low["band"] == "low"

    high = compute("decaf", {
        "emrcd": "5b", "eosinopenia": True, "consolidation": True,
        "acidosis": True, "atrial_fibrillation": True,
    })
    assert high["score"] == 6
    assert high["band"] == "high"


# -- asthma and sleep --------------------------------------------------------


def test_act_bands():
    """The bands are the ones of GINA.

    A score of 20 or more is well controlled, 16-19 is not well
    controlled and 5-15 is very poorly controlled.
    """
    best = compute("act", {f"act{index}": 5 for index in range(1, 6)})
    assert best["score"] == 25
    assert best["band"] == "well controlled"

    # 20 is the first score of the well-controlled band.
    lowest_well = compute("act", {f"act{index}": 4 for index in range(1, 6)})
    assert lowest_well["score"] == 20
    assert lowest_well["band"] == "well controlled"

    # 19 is the last score of the not-well-controlled band.
    highest_not_well = compute("act", {**{f"act{index}": 4 for index in range(1, 5)}, "act5": 3})
    assert highest_not_well["score"] == 19
    assert highest_not_well["band"] == "not well controlled"

    # 15 is the last score of the very-poorly-controlled band.
    very_poor = compute("act", {f"act{index}": 3 for index in range(1, 6)})
    assert very_poor["score"] == 15
    assert very_poor["band"] == "very poorly controlled"

    # 16 is the first score of the not-well-controlled band.
    lowest_not_well = compute("act", {**{f"act{index}": 3 for index in range(1, 5)}, "act5": 4})
    assert lowest_not_well["score"] == 16
    assert lowest_not_well["band"] == "not well controlled"


def test_stop_bang_bands():
    low = compute("stop_bang", {
        "snoring": True, "tired": True, "observed_apnoea": False,
        "hypertension": False, "bmi_gt_35": False, "age_gt_50": False,
        "neck_gt_40": False, "male": False,
    })
    assert low["score"] == 2
    assert low["band"] == "low"

    intermediate = {
        "snoring": True, "tired": True, "observed_apnoea": True,
        "hypertension": False, "bmi_gt_35": False, "age_gt_50": False,
        "neck_gt_40": False, "male": False,
    }
    assert compute("stop_bang", intermediate)["band"] == "intermediate"

    high = {**intermediate, "hypertension": True, "male": True}
    assert compute("stop_bang", high)["band"] == "high"


def test_epworth_bands():
    assert compute("epworth", {f"ess{index}": 0 for index in range(1, 9)})["band"] == "normal"
    assert compute("epworth", {f"ess{index}": 2 for index in range(1, 9)})["band"] == "severe"


# -- pulmonary embolism ------------------------------------------------------


def test_wells_pe_three_and_two_tier():
    none = {
        "clinical_signs_dvt": False, "pe_more_likely": False,
        "heart_rate_gt_100": False, "immobilisation_or_surgery": False,
        "previous_vte": False, "haemoptysis": False, "malignancy": False,
    }
    low = compute("wells_pe", none)
    assert low["score"] == 0
    assert low["band"] == "low"
    assert low["two_tier"] == "unlikely"

    high = compute("wells_pe", {
        **none, "clinical_signs_dvt": True, "pe_more_likely": True,
        "previous_vte": True,
    })
    assert high["score"] == 7.5
    assert high["band"] == "high"
    assert high["two_tier"] == "likely"


def test_perc_is_negative_only_when_all_criteria_are_absent():
    absent = {
        "age_ge_50": False, "heart_rate_ge_100": False, "spo2_lt_95": False,
        "haemoptysis": False, "oestrogen_use": False, "prior_vte": False,
        "unilateral_leg_swelling": False, "surgery_trauma_4wk": False,
    }
    negative = compute("perc", absent)
    assert negative["score"] == 0
    assert negative["band"] == "PERC negative"
    assert "no D-dimer" in negative["detail"]

    positive = compute("perc", {**absent, "haemoptysis": True})
    assert positive["score"] == 1
    assert positive["band"] == "PERC positive"


# -- interstitial lung disease ----------------------------------------------


def test_gap_index_stages():
    stage_one = compute("gap_ipf", {
        "sex": "female", "age": 60,
        "fvc_percent_predicted": 80, "dlco_percent_predicted": 60,
    })
    assert stage_one["score"] == 0
    assert stage_one["band"] == "Stage I"

    stage_two = compute("gap_ipf", {
        "sex": "male", "age": 70,
        "fvc_percent_predicted": 50, "dlco_percent_predicted": 36,
    })
    assert stage_two["score"] == 5
    assert stage_two["band"] == "Stage II"

    stage_three = compute("gap_ipf", {
        "sex": "male", "age": 70,
        "fvc_percent_predicted": 40, "dlco_percent_predicted": 30,
    })
    assert stage_three["score"] == 7
    assert stage_three["band"] == "Stage III"


# -- gas exchange ------------------------------------------------------------


def test_abg_normal():
    result = compute("abg", {
        "ph": 7.40, "paco2_mmhg": 40, "hco3_mmol_l": 24,
        "pao2_mmhg": 90, "fio2": 0.21, "age": 40,
    })
    assert result["band"] == "Normal acid–base balance"
    assert result["pf_ratio_mmhg"] == 429
    assert 9 < result["aa_gradient_mmhg"] < 11


def test_abg_acute_and_chronic_respiratory_acidosis():
    acute = compute("abg", {
        "ph": 7.20, "paco2_mmhg": 70, "hco3_mmol_l": 26, "pao2_mmhg": 60,
    })
    assert acute["band"] == "Acute respiratory acidosis"

    chronic = compute("abg", {
        "ph": 7.30, "paco2_mmhg": 70, "hco3_mmol_l": 34, "pao2_mmhg": 60,
    })
    assert chronic["band"] == "Chronic respiratory acidosis"


def test_abg_metabolic_acidosis_and_winters_formula():
    appropriate = compute("abg", {
        "ph": 7.25, "paco2_mmhg": 25, "hco3_mmol_l": 11, "pao2_mmhg": 90,
    })
    assert "appropriate respiratory compensation" in appropriate["band"]

    overbreathing = compute("abg", {
        "ph": 7.25, "paco2_mmhg": 15, "hco3_mmol_l": 11, "pao2_mmhg": 90,
    })
    assert "superimposed respiratory alkalosis" in overbreathing["band"]


def test_abg_reports_a_raised_aa_gradient():
    result = compute("abg", {
        "ph": 7.40, "paco2_mmhg": 40, "hco3_mmol_l": 24,
        "pao2_mmhg": 60, "fio2": 0.21, "age": 40,
    })
    assert result["aa_gradient_mmhg"] > 30
    assert any("points to a problem with oxygen transfer" in note for note in result["notes"])


def test_abg_fio2_accepts_a_percentage():
    as_fraction = compute("abg", {
        "ph": 7.40, "paco2_mmhg": 40, "hco3_mmol_l": 24,
        "pao2_mmhg": 100, "fio2": 0.5,
    })
    as_percent = compute("abg", {
        "ph": 7.40, "paco2_mmhg": 40, "hco3_mmol_l": 24,
        "pao2_mmhg": 100, "fio2": 50,
    })
    assert as_fraction["pf_ratio_mmhg"] == as_percent["pf_ratio_mmhg"] == 200


def test_dlco_severity_prefers_the_z_score():
    assert compute("dlco_severity", {
        "dlco_percent_predicted": 40, "dlco_z_score": -1.0,
    })["band"] == "within the reference range"
    assert compute("dlco_severity", {
        "dlco_percent_predicted": 40, "dlco_z_score": -2.0,
    })["band"] == "mild"
    assert compute("dlco_severity", {
        "dlco_percent_predicted": 40, "dlco_z_score": -3.0,
    })["band"] == "moderate"
    assert compute("dlco_severity", {
        "dlco_percent_predicted": 40, "dlco_z_score": -5.0,
    })["band"] == "severe"


def test_dlco_severity_falls_back_to_percent_predicted():
    assert compute("dlco_severity", {"dlco_percent_predicted": 70})["band"] == "mild"
    assert compute("dlco_severity", {"dlco_percent_predicted": 50})["band"] == "moderate"
    assert compute("dlco_severity", {"dlco_percent_predicted": 30})["band"] == "severe"


# -- function tests ----------------------------------------------------------


def test_six_minute_walk_uses_the_enright_equations():
    male = compute("six_mwt", {
        "distance_m": 400, "age": 70, "height_cm": 170,
        "weight_kg": 70, "sex": "male",
    })
    assert male["predicted_distance_m"] == pytest.approx(503.3, abs=0.2)
    assert male["score"] == pytest.approx(79.5, abs=0.1)

    female = compute("six_mwt", {
        "distance_m": 400, "age": 60, "height_cm": 160,
        "weight_kg": 60, "sex": "female",
    })
    assert female["predicted_distance_m"] == pytest.approx(520.4, abs=0.2)


def test_six_minute_walk_flags_a_desaturation():
    result = compute("six_mwt", {
        "distance_m": 300, "age": 60, "height_cm": 160,
        "weight_kg": 60, "sex": "female",
        "pre_spo2": 96, "post_spo2": 86,
    })
    assert any("below 88" in note for note in result["notes"])


def test_bronchodilator_response_needs_more_than_ten_percent_of_the_predicted():
    """The criterion is the one of the ERS/ATS technical standard of 2022.

    The standard of 2007 used 12 % of the baseline and 200 mL. The
    standard of 2022 uses a change of **more than 10 % of the
    predicted value** in the FEV1 or the FVC, and it does not use the
    volume criterion any more.
    """
    positive = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.21, "fev1_predicted_l": 2.0,
    })
    assert positive["band"] == "positive"

    # Exactly 10 % of the predicted value is not *more than* 10 %.
    exactly_ten = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.2, "fev1_predicted_l": 2.0,
    })
    assert exactly_ten["band"] == "negative"

    too_small = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.15, "fev1_predicted_l": 2.0,
    })
    assert too_small["band"] == "negative"

    # The change is read against the predicted value and not against
    # the baseline: a 12 % change of the baseline is 6 % of a predicted
    # value that is twice as large, and that is negative.
    against_baseline = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.24, "fev1_predicted_l": 4.0,
    })
    assert against_baseline["band"] == "negative"

    # The volume criterion of 200 mL is gone: a small change of a small
    # predicted value is positive.
    small_volume = compute("bronchodilator_response", {
        "pre_fev1_l": 1.0, "post_fev1_l": 1.11, "fev1_predicted_l": 1.0,
    })
    assert small_volume["band"] == "positive"

    assert any("2022" in note for note in positive["notes"])


def test_bronchodilator_response_can_be_positive_by_fvc():
    result = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.05, "fev1_predicted_l": 2.0,
        "pre_fvc_l": 3.0, "post_fvc_l": 3.4, "fvc_predicted_l": 3.0,
    })
    assert result["band"] == "positive"
    assert "FVC" in result["detail"]


# -- prognosis ---------------------------------------------------------------


def test_charlson_weights_and_age():
    none = {
        "myocardial_infarction": False, "congestive_heart_failure": False,
        "peripheral_vascular_disease": False, "cerebrovascular_disease": False,
        "dementia": False, "chronic_pulmonary_disease": False,
        "connective_tissue_disease": False, "peptic_ulcer_disease": False,
        "mild_liver_disease": False, "diabetes": False, "hemiplegia": False,
        "moderate_severe_renal_disease": False,
        "diabetes_with_complications": False, "any_tumour": False,
        "leukaemia": False, "lymphoma": False,
        "moderate_severe_liver_disease": False,
        "metastatic_solid_tumour": False, "aids": False,
    }
    assert compute("charlson", {**none, "age": 40})["score"] == 0
    assert compute("charlson", {**none, "age": 85})["score"] == 4
    assert compute("charlson", {
        **none, "age": 40, "metastatic_solid_tumour": True,
    })["score"] == 6
    assert compute("charlson", {
        **none, "age": 40,
        "myocardial_infarction": True, "hemiplegia": True,
        "moderate_severe_liver_disease": True,
    })["score"] == 6


# -- pneumonia severity and sepsis ------------------------------------------


def psi_base(**overrides):
    base = {
        "age": 40, "sex": "male",
        "nursing_home": False, "neoplastic_disease": False,
        "liver_disease": False, "congestive_heart_failure": False,
        "cerebrovascular_disease": False, "renal_disease": False,
        "altered_mental_status": False,
        "respiratory_rate": 18, "systolic_bp": 120,
        "temperature_c": 37.0, "heart_rate": 80,
        "ph": 7.40, "bun_mg_dl": 14, "sodium_mmol_l": 140,
        "glucose_mg_dl": 100, "hematocrit_percent": 40,
        "pao2_mmhg": 90, "spo2_percent": 96,
        "pleural_effusion": False,
    }
    base.update(overrides)
    return base


def test_psi_class_one_is_a_screen_not_a_point_total():
    result = compute("psi", psi_base())
    assert result["score"] is None
    assert result["band"] == "Class I"
    assert result["score_display"] == "Class I"


def test_psi_refuses_class_one_without_oxygenation():
    result = compute("psi", psi_base(pao2_mmhg=None, spo2_percent=None))
    assert result["band"] == "Indeterminate"
    assert result["score"] is None


def test_psi_stages_the_point_total():
    assert compute("psi", psi_base(age=60))["band"] == "Class II"
    assert compute("psi", psi_base(age=80))["band"] == "Class III"
    assert compute("psi", psi_base(age=100))["band"] == "Class IV"
    assert compute("psi", psi_base(age=100, neoplastic_disease=True))["score"] == 130
    assert compute("psi", psi_base(
        age=100, neoplastic_disease=True, nursing_home=True,
    ))["band"] == "Class V"


def test_psi_uses_the_female_age_adjustment():
    result = compute("psi", psi_base(age=60, sex="female"))
    assert result["score"] == 50


def test_psi_says_when_the_total_is_a_lower_bound():
    result = compute("psi", psi_base(
        age=60, ph=None, bun_mg_dl=None, sodium_mmol_l=None,
        glucose_mg_dl=None, hematocrit_percent=None,
    ))
    assert "lower bound" in result["detail"]
    assert len(result["missing_inputs"]) == 5


def test_qsofa_threshold():
    absent = {"rr_ge_22": False, "altered_mentation": False, "sbp_le_100": False}
    assert compute("qsofa", absent)["band"] == "not high risk"
    one = {**absent, "rr_ge_22": True}
    assert compute("qsofa", one)["band"] == "not high risk"
    two = {**one, "sbp_le_100": True}
    assert compute("qsofa", two)["band"] == "high risk"
    assert compute("qsofa", two)["score"] == 2


# -- pulmonary embolism prognosis and pretest probability --------------------


def test_spesi_is_low_risk_only_at_zero():
    absent = {
        "age_gt_80": False, "cancer": False, "chronic_cardiopulmonary": False,
        "heart_rate_ge_110": False, "sbp_lt_100": False, "spo2_lt_90": False,
    }
    low = compute("spesi", absent)
    assert low["score"] == 0
    assert low["band"] == "low risk"
    high = compute("spesi", {**absent, "age_gt_80": True})
    assert high["score"] == 1
    assert high["band"] == "high risk"


def test_revised_geneva_heart_rate_bands():
    base = {
        "age_gt_65": False, "previous_vte": False,
        "surgery_or_fracture_1mo": False, "active_malignancy": False,
        "unilateral_leg_pain": False, "haemoptysis": False,
        "leg_palpation_edema": False,
    }
    assert compute("geneva_revised", {**base, "heart_rate": 74})["score"] == 0
    assert compute("geneva_revised", {**base, "heart_rate": 75})["score"] == 3
    assert compute("geneva_revised", {**base, "heart_rate": 94})["score"] == 3
    assert compute("geneva_revised", {**base, "heart_rate": 95})["score"] == 5


def test_revised_geneva_bands():
    base = {
        "age_gt_65": False, "previous_vte": False,
        "surgery_or_fracture_1mo": False, "active_malignancy": False,
        "unilateral_leg_pain": False, "haemoptysis": False,
        "leg_palpation_edema": False, "heart_rate": 74,
    }
    assert compute("geneva_revised", base)["band"] == "low"
    intermediate = {**base, "age_gt_65": True, "previous_vte": True, "heart_rate": 95}
    assert compute("geneva_revised", intermediate)["band"] == "intermediate"
    assert compute("geneva_revised", {
        **intermediate, "unilateral_leg_pain": True,
    })["band"] == "high"


# -- pleural fluid -----------------------------------------------------------


def test_lights_criteria_transudate_and_exudate():
    transudate = compute("lights_criteria", {
        "pleural_protein_g_dl": 1.0, "serum_protein_g_dl": 7.0,
        "pleural_ldh_iu_l": 50, "serum_ldh_iu_l": 200,
        "serum_ldh_upper_limit_iu_l": 250,
    })
    assert transudate["band"] == "transudate"

    by_protein = compute("lights_criteria", {
        "pleural_protein_g_dl": 4.0, "serum_protein_g_dl": 6.0,
        "pleural_ldh_iu_l": 50, "serum_ldh_iu_l": 200,
        "serum_ldh_upper_limit_iu_l": 250,
    })
    assert by_protein["band"] == "exudate"

    by_ratio = compute("lights_criteria", {
        "pleural_protein_g_dl": 1.0, "serum_protein_g_dl": 7.0,
        "pleural_ldh_iu_l": 150, "serum_ldh_iu_l": 200,
        "serum_ldh_upper_limit_iu_l": 250,
    })
    assert by_ratio["band"] == "exudate"

    by_absolute = compute("lights_criteria", {
        "pleural_protein_g_dl": 1.0, "serum_protein_g_dl": 7.0,
        "pleural_ldh_iu_l": 100, "serum_ldh_iu_l": 200,
        "serum_ldh_upper_limit_iu_l": 100,
    })
    assert by_absolute["band"] == "exudate"


def test_lights_criteria_does_not_call_a_missing_criterion_negative():
    result = compute("lights_criteria", {
        "pleural_protein_g_dl": 1.0, "serum_protein_g_dl": 7.0,
        "pleural_ldh_iu_l": 100, "serum_ldh_iu_l": 200,
    })
    assert result["band"] == "indeterminate"
    third = result["components"][2]
    assert third["points"] is None
    assert "not assessable" in third["detail"]


# -- ventilation -------------------------------------------------------------


def test_rsbi_threshold():
    assert compute("rsbi", {
        "respiratory_rate": 20, "tidal_volume_ml": 500,
    })["band"] == "favourable"
    boundary = compute("rsbi", {
        "respiratory_rate": 21, "tidal_volume_ml": 200,
    })
    assert boundary["score"] == 105
    assert boundary["band"] == "unfavourable"


def test_rox_index_bands():
    low = compute("rox_index", {
        "spo2_percent": 95, "fio2": 40, "respiratory_rate": 20,
    })
    assert low["band"] == "low risk of failure"
    middle = compute("rox_index", {
        "spo2_percent": 90, "fio2": 60, "respiratory_rate": 35,
    })
    assert middle["band"] == "indeterminate"
    high = compute("rox_index", {
        "spo2_percent": 90, "fio2": 100, "respiratory_rate": 30,
    })
    assert high["band"] == "high risk of failure"


def test_rox_index_accepts_a_fio2_fraction():
    as_fraction = compute("rox_index", {
        "spo2_percent": 95, "fio2": 0.4, "respiratory_rate": 20,
    })
    as_percent = compute("rox_index", {
        "spo2_percent": 95, "fio2": 40, "respiratory_rate": 20,
    })
    assert as_fraction["score"] == as_percent["score"]


def test_ards_berlin_severity_and_definition():
    def ards(pao2, peep=5, bilateral=True, alternative=False, within_week=True):
        return compute("ards_berlin", {
            "within_one_week": within_week,
            "pao2_mmhg": pao2, "fio2": 100, "peep_cmh2o": peep,
            "bilateral_infiltrates": bilateral,
            "alternative_explanation": alternative,
        })

    assert ards(300)["band"] == "mild"
    assert ards(250)["band"] == "mild"
    assert ards(200)["band"] == "moderate"
    assert ards(150)["band"] == "moderate"
    assert ards(100)["band"] == "severe"
    assert ards(80)["band"] == "severe"
    assert ards(150, peep=4)["band"] == "does not meet the Berlin definition"
    assert ards(150, bilateral=False)["band"] == "does not meet the Berlin definition"
    assert ards(150, alternative=True)["band"] == "does not meet the Berlin definition"
    assert ards(150, within_week=False)["band"] == "does not meet the Berlin definition"


def test_ards_berlin_needs_the_paO2_too_high_to_be_ards():
    result = compute("ards_berlin", {
        "within_one_week": True,
        "pao2_mmhg": 400, "fio2": 100, "peep_cmh2o": 5,
        "bilateral_infiltrates": True,
        "alternative_explanation": False,
    })
    assert result["band"] == "does not meet the Berlin definition"
    assert result["meets_definition"] is False


# -- COPD, interstitial disease and bronchiectasis ---------------------------


def test_dose_index_points_and_threshold():
    low = compute("dose_index", {
        "mmrc": 1, "fev1_percent_predicted": 80,
        "current_smoker": False, "exacerbations_past_year": 0,
    })
    assert low["score"] == 0
    assert low["band"] == "lower risk"

    high = compute("dose_index", {
        "mmrc": 2, "fev1_percent_predicted": 30,
        "current_smoker": True, "exacerbations_past_year": 2,
    })
    assert high["score"] == 4
    assert high["band"] == "high risk"

    worst = compute("dose_index", {
        "mmrc": 4, "fev1_percent_predicted": 25,
        "current_smoker": True, "exacerbations_past_year": 3,
    })
    assert worst["score"] == 7


def test_composite_physiologic_index_formula():
    result = compute("cpi", {
        "dlco_percent_predicted": 50,
        "fvc_percent_predicted": 70,
        "fev1_percent_predicted": 80,
    })
    assert result["score"] == pytest.approx(48.6, abs=0.05)
    assert "no published severity cut-off" in result["detail"]


def test_faced_points_and_bands():
    mild = compute("faced", {
        "fev1_percent_predicted": 60, "age": 60,
        "pseudomonas_colonization": False, "lobes_involved": 2, "mmrc": 1,
    })
    assert mild["score"] == 0
    assert mild["band"] == "mild"

    severe = compute("faced", {
        "fev1_percent_predicted": 25, "age": 70,
        "pseudomonas_colonization": True, "lobes_involved": 3, "mmrc": 3,
    })
    assert severe["score"] == 6
    assert severe["band"] == "severe"


# -- sleep, asthma and lung function interpretation --------------------------


def test_osa_severity_bands():
    assert compute("osa_severity", {"ahi": 4.9})["band"] == "no obstructive sleep apnoea"
    assert compute("osa_severity", {"ahi": 5})["band"] == "mild"
    assert compute("osa_severity", {"ahi": 14.9})["band"] == "mild"
    assert compute("osa_severity", {"ahi": 15})["band"] == "moderate"
    assert compute("osa_severity", {"ahi": 29.9})["band"] == "moderate"
    assert compute("osa_severity", {"ahi": 30})["band"] == "severe"


def test_feno_adult_thresholds():
    assert compute("feno", {"feno_ppb": 24})["band"] == "low"
    assert compute("feno", {"feno_ppb": 25})["band"] == "intermediate"
    assert compute("feno", {"feno_ppb": 50})["band"] == "intermediate"
    assert compute("feno", {"feno_ppb": 51})["band"] == "high"


def test_spirometry_pattern_and_severity():
    normal = compute("spirometry_pattern", {
        "fev1_fvc_z": 0, "fvc_z": 0, "fev1_z": 0,
    })
    assert normal["band"] == "Normal spirometry"
    assert "no reduction" in normal["detail"]

    obstruction = compute("spirometry_pattern", {
        "fev1_fvc_z": -2, "fvc_z": 0, "fev1_z": -2,
    })
    assert obstruction["band"] == "Obstructive pattern"
    assert "mild reduction" in obstruction["detail"]

    restriction = compute("spirometry_pattern", {
        "fev1_fvc_z": 0, "fvc_z": -2, "fev1_z": -1,
    })
    assert restriction["band"] == "Restrictive pattern"

    mixed = compute("spirometry_pattern", {
        "fev1_fvc_z": -2, "fvc_z": -2, "fev1_z": -3,
    })
    assert mixed["band"] == "Mixed pattern"
    assert "moderate reduction" in mixed["detail"]

    assert "severe reduction" in compute("spirometry_pattern", {
        "fev1_fvc_z": -2, "fvc_z": 0, "fev1_z": -4.1,
    })["detail"]


# -- performance status and cancer stage -------------------------------------


def test_ecog_grades_and_descriptions():
    assert compute("ecog", {"ecog": 0})["band"] == "ECOG 0"
    assert "Fully active" in compute("ecog", {"ecog": 0})["detail"]
    assert compute("ecog", {"ecog": 5})["band"] == "ECOG 5"


def test_who_functional_class():
    assert compute("who_fc", {"who_fc": 1})["band"] == "Class I"
    assert compute("who_fc", {"who_fc": 4})["band"] == "Class IV"
    assert compute("who_fc", {"who_fc": 3})["score_display"] == "WHO FC III"


def test_tnm_eighth_edition_stage_groups():
    def stage(t, n, m):
        return compute("tnm_lung", {
            "t_stage": t, "n_stage": n, "m_stage": m,
        })["band"]

    assert stage("tis", "n0", "m0") == "Stage 0"
    assert stage("t1a", "n0", "m0") == "Stage IA1"
    assert stage("t1c", "n0", "m0") == "Stage IA3"
    assert stage("t2a", "n0", "m0") == "Stage IB"
    assert stage("t2b", "n0", "m0") == "Stage IIA"
    assert stage("t3", "n0", "m0") == "Stage IIB"
    assert stage("t1a", "n1", "m0") == "Stage IIB"
    assert stage("t3", "n1", "m0") == "Stage IIIA"
    assert stage("t4", "n0", "m0") == "Stage IIIA"
    assert stage("t2a", "n2", "m0") == "Stage IIIA"
    assert stage("t3", "n2", "m0") == "Stage IIIB"
    # The eighth edition puts a T4 with N1 in stage IIIA and a T4 with N2
    # in stage IIIB: stage IIIA holds T4 N0/N1 and T3/T4 N1, stage IIIB
    # holds T3/T4 N2. The table is in Goldstraw et al. 2016, Table 5.
    assert stage("t4", "n1", "m0") == "Stage IIIA"
    assert stage("t4", "n2", "m0") == "Stage IIIB"
    assert stage("t1a", "n3", "m0") == "Stage IIIB"
    assert stage("t3", "n3", "m0") == "Stage IIIC"
    assert stage("t4", "n3", "m0") == "Stage IIIC"
    assert stage("t1a", "n0", "m1a") == "Stage IVA"
    assert stage("t4", "n3", "m1b") == "Stage IVA"
    assert stage("t1a", "n0", "m1c") == "Stage IVB"


def test_tnm_refuses_carcinoma_in_situ_with_spread():
    with pytest.raises(ValueError):
        compute("tnm_lung", {"t_stage": "tis", "n_stage": "n1", "m_stage": "m0"})
