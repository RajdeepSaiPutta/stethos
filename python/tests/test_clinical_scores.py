"""Tests of the clinical scores.

Every score is a published rule, so the test checks the arithmetic at
the boundaries the paper defines - not a snapshot of whatever the code
happened to compute. A score that moves its cut-off by one point is a
different score.
"""

from __future__ import annotations

import pytest

from clinical import SCORE_IDS, compute, registry, score_spec


def sample_inputs(spec):
    """A valid input set for a spec, used to prove every score runs."""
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
            values[field["id"]] = low if low > 0 else min(high, max(low, 1))
    return values


def test_registry_is_complete_and_unique():
    scores = registry()
    assert len(scores) == len(SCORE_IDS) == 19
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


def test_bronchodilator_response_needs_more_than_ten_percent_and_200_ml():
    """The criterion is the one of the ERS/ATS technical standard of 2022.

    The standard of 2007 used 12 % and 200 mL; the standard of 2022
    lowered the relative criterion to more than 10 % and kept the
    volume criterion at 200 mL. Both conditions have to hold.
    """
    positive = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.3,
    })
    assert positive["band"] == "positive"

    # Between 10 % and 12 %: positive under the 2022 standard, negative
    # under the older one.
    between = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.21,
    })
    assert between["band"] == "positive"

    # Exactly 10 % is not *more than* 10 %.
    exactly_ten = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.2,
    })
    assert exactly_ten["band"] == "negative"

    too_small = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.15,
    })
    assert too_small["band"] == "negative"

    # More than 10 %, but less than 200 mL.
    big_percent_small_volume = compute("bronchodilator_response", {
        "pre_fev1_l": 1.0, "post_fev1_l": 1.11,
    })
    assert big_percent_small_volume["band"] == "negative"

    # The score says which standard it follows.
    assert any("2022" in note for note in positive["notes"])
    assert any("2007" in note for note in positive["notes"])


def test_bronchodilator_response_can_be_positive_by_fvc():
    result = compute("bronchodilator_response", {
        "pre_fev1_l": 2.0, "post_fev1_l": 2.05,
        "pre_fvc_l": 3.0, "post_fvc_l": 3.4,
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
