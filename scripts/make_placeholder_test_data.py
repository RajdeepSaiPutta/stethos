#!/usr/bin/env python3
"""Write the placeholder test data of every feature of Stethos.

The placeholders are synthetic. They exist so that every panel and every
published instrument can be exercised, demonstrated and tested without a
patient and without a corpus. They are not measurements of anybody.

Two things decide the placeholders:

* the **form** of every instrument comes from ``python/clinical``, the
  rule that computes the score. The generator asks the registry for the
  inputs and refuses to write a file when one of them has no
  placeholder, so a new input cannot be forgotten and no file can carry
  a value the app does not draw;
* the **numbers** come from the table below, which states one plausible
  case per instrument so the demo shows a recognisable band (CURB-65 of
  2, a Wells score in the "PE likely" group, a GAP index of stage II).

Run it:

    python scripts/make_placeholder_test_data.py

It writes:

* ``test-data/clinical-scores/<id>.json`` — one file per instrument
* ``test-data/clinical-scores/index.json`` — the index of all of them
* ``test-data/clinical-scores/expected-results.json`` — what the local
  rule computes from the placeholders, so a test can check the app
* ``test-data/clinical-scores/missing-data/*.json`` — the cases where a
  value was not measured, so the app has to report it as absent
* ``test-data/adherence/inhaler-placeholder.wav`` — a synthetic inhaler recording
* ``test-data/demo/patient.json`` — a placeholder patient
* ``test-data/demo/panels.json`` — the placeholder file of every panel
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from clinical import compute as compute_score  # noqa: E402
from clinical import registry  # noqa: E402

TEST_DATA = REPO_ROOT / "test-data"

SYNTHETIC_NOTE = (
    "Synthetic placeholder values for a demo or a test. They are not the "
    "measurements of a patient and they are not a clinical finding."
)

#: One plausible case per instrument. Every input of every instrument
#: of the registry has to appear here; the generator refuses to write a
#: file when one is missing, and refuses to write a value the form does
#: not accept.
PLACEHOLDERS: Dict[str, Dict[str, Any]] = {
    "curb65": {
        "confusion": False,
        "urea_gt_7": True,
        "rr_ge_30": False,
        "hypotension": False,
        "age_ge_65": True,
    },
    "crb65": {
        "confusion": False,
        "rr_ge_30": False,
        "hypotension": False,
        "age_ge_65": True,
    },
    "bode": {
        "bmi": 26.4,
        "fev1_percent_predicted": 45.0,
        "mmrc": 2,
        "six_minute_walk_m": 320,
    },
    "gold_grade": {
        "fev1_percent_predicted": 45.0,
        "fev1_fvc_ratio_percent": 52.0,
    },
    "gold_abe": {
        "moderate_exacerbations": 1,
        "hospitalised_exacerbation": False,
        "cat": 12,
        "mmrc": 2,
    },
    "mmrc": {"mmrc": 2},
    "cat": {
        "cat1": 2,
        "cat2": 2,
        "cat3": 1,
        "cat4": 2,
        "cat5": 1,
        "cat6": 2,
        "cat7": 1,
        "cat8": 2,
    },
    "decaf": {
        "emrcd": "5a",
        "eosinopenia": False,
        "consolidation": False,
        "acidosis": False,
        "atrial_fibrillation": True,
    },
    "act": {
        "act1": 3,
        "act2": 4,
        "act3": 3,
        "act4": 4,
        "act5": 4,
    },
    "stop_bang": {
        "snoring": True,
        "tired": True,
        "observed_apnoea": True,
        "hypertension": True,
        "bmi_gt_35": False,
        "age_gt_50": True,
        "neck_gt_40": True,
        "male": True,
    },
    "epworth": {
        "ess1": 2,
        "ess2": 2,
        "ess3": 1,
        "ess4": 2,
        "ess5": 1,
        "ess6": 1,
        "ess7": 2,
        "ess8": 0,
    },
    "wells_pe": {
        "clinical_signs_dvt": True,
        "pe_more_likely": True,
        "heart_rate_gt_100": False,
        "immobilisation_or_surgery": False,
        "previous_vte": False,
        "haemoptysis": False,
        "malignancy": False,
    },
    "perc": {
        "age_ge_50": True,
        "heart_rate_ge_100": False,
        "spo2_lt_95": True,
        "haemoptysis": False,
        "oestrogen_use": False,
        "prior_vte": False,
        "unilateral_leg_swelling": False,
        "surgery_trauma_4wk": False,
    },
    "gap_ipf": {
        "sex": "male",
        "age": 68,
        "fvc_percent_predicted": 62.0,
        "dlco_percent_predicted": 44.0,
    },
    "abg": {
        "ph": 7.38,
        "paco2_mmhg": 42.0,
        "hco3_mmol_l": 23.0,
        "pao2_mmhg": 68.0,
        "fio2": 0.21,
        "age": 68,
        "barometric_pressure_mmhg": 760,
    },
    "dlco_severity": {
        "dlco_percent_predicted": 44.0,
        "dlco_z_score": -2.1,
        "kco_percent_predicted": 52.0,
    },
    "six_mwt": {
        "distance_m": 320,
        "age": 68,
        "height_cm": 172.0,
        "weight_kg": 78.0,
        "sex": "male",
        "pre_spo2": 93,
        "post_spo2": 89,
        "borg_dyspnoea": 4,
    },
    "bronchodilator_response": {
        "pre_fev1_l": 1.4,
        "post_fev1_l": 1.63,
        "fev1_predicted_l": 3.8,
        "pre_fvc_l": 2.8,
        "post_fvc_l": 3.0,
        "fvc_predicted_l": 4.6,
    },
    "charlson": {
        "myocardial_infarction": False,
        "congestive_heart_failure": False,
        "peripheral_vascular_disease": False,
        "cerebrovascular_disease": False,
        "dementia": False,
        "chronic_pulmonary_disease": True,
        "connective_tissue_disease": False,
        "peptic_ulcer_disease": False,
        "mild_liver_disease": False,
        "diabetes": True,
        "hemiplegia": False,
        "moderate_severe_renal_disease": False,
        "diabetes_with_complications": False,
        "any_tumour": False,
        "leukaemia": False,
        "lymphoma": False,
        "moderate_severe_liver_disease": False,
        "metastatic_solid_tumour": False,
        "aids": False,
        "age": 68,
    },
    "psi": {
        "age": 68,
        "sex": "male",
        "nursing_home": False,
        "neoplastic_disease": False,
        "liver_disease": False,
        "congestive_heart_failure": False,
        "cerebrovascular_disease": False,
        "renal_disease": False,
        "altered_mental_status": False,
        "respiratory_rate": 24,
        "systolic_bp": 118,
        "temperature_c": 38.6,
        "heart_rate": 104,
        "ph": 7.38,
        "bun_mg_dl": 26,
        "sodium_mmol_l": 136,
        "glucose_mg_dl": 128,
        "hematocrit_percent": 38,
        "pao2_mmhg": 68,
        "spo2_percent": 92,
        "pleural_effusion": False,
    },
    "qsofa": {
        "rr_ge_22": True,
        "altered_mentation": False,
        "sbp_le_100": False,
    },
    "spesi": {
        "age_gt_80": False,
        "cancer": False,
        "chronic_cardiopulmonary": True,
        "heart_rate_ge_110": False,
        "sbp_lt_100": False,
        "spo2_lt_90": False,
    },
    "geneva_revised": {
        "age_gt_65": True,
        "previous_vte": False,
        "surgery_or_fracture_1mo": False,
        "active_malignancy": False,
        "unilateral_leg_pain": True,
        "haemoptysis": False,
        "heart_rate": 88,
        "leg_palpation_edema": False,
    },
    "lights_criteria": {
        "pleural_protein_g_dl": 2.8,
        "serum_protein_g_dl": 6.5,
        "pleural_ldh_iu_l": 140,
        "serum_ldh_iu_l": 200,
        "serum_ldh_upper_limit_iu_l": 240,
    },
    "rsbi": {
        "respiratory_rate": 26,
        "tidal_volume_ml": 320,
    },
    "rox_index": {
        "spo2_percent": 92,
        "fio2": 40,
        "respiratory_rate": 26,
    },
    "ards_berlin": {
        "within_one_week": True,
        "pao2_mmhg": 68,
        "fio2": 40,
        "peep_cmh2o": 5,
        "bilateral_infiltrates": True,
        "alternative_explanation": False,
    },
    "dose_index": {
        "mmrc": 2,
        "fev1_percent_predicted": 45.0,
        "current_smoker": True,
        "exacerbations_past_year": 1,
    },
    "cpi": {
        "dlco_percent_predicted": 44.0,
        "fvc_percent_predicted": 62.0,
        "fev1_percent_predicted": 45.0,
    },
    "faced": {
        "fev1_percent_predicted": 45.0,
        "age": 68,
        "pseudomonas_colonization": False,
        "lobes_involved": 3,
        "mmrc": 2,
    },
    "osa_severity": {"ahi": 28.0},
    "feno": {"feno_ppb": 38},
    "spirometry_pattern": {
        "fev1_fvc_z": -2.2,
        "fvc_z": -1.0,
        "fev1_z": -2.3,
    },
    "ecog": {"ecog": 1},
    "who_fc": {"who_fc": 2},
    "tnm_lung": {
        "t_stage": "t2b",
        "n_stage": "n1",
        "m_stage": "m0",
    },
    "acid_base_solver": {
        "ph": 7.32,
        "paco2_mmhg": 36,
        "hco3_mmol_l": 19,
        "sodium_mmol_l": 138,
        "chloride_mmol_l": 104,
        "albumin_g_dl": 3.8,
        "pao2_mmhg": 72,
        "fio2": 0.21,
        "barometric_pressure_mmhg": 760,
    },
    "smoking_history": {
        "cigarettes_per_day": 20,
        "years_smoking": 30,
        "time_to_first_cigarette": "6 to 30",
        "smoke_more_often_now": True,
        "hardest_to_give_up": True,
        "smoke_when_ill": False,
    },
    "cockcroft_gault": {
        "age": 68,
        "weight_kg": 78,
        "sex": "male",
        "creatinine_mg_dl": 1.1,
    },
    "ckd_epi_2021": {
        "creatinine_mg_dl": 1.1,
        "age": 68,
        "sex": "male",
    },
    "volume_doubling_time": {
        "baseline_volume_mm3": 120,
        "followup_volume_mm3": 145,
        "interval_days": 180,
    },
    "ct_cardiac_ratios": {
        "rv_diameter_mm": 42,
        "lv_diameter_mm": 38,
        "pa_diameter_mm": 32,
        "aorta_diameter_mm": 30,
    },
    "lus_bline_score": {
        "b_lines_zone1": 3,
        "b_lines_zone2": 3,
        "b_lines_zone3": 1,
        "b_lines_zone4": 0,
        "b_lines_zone5": 3,
        "b_lines_zone6": 3,
        "b_lines_zone7": 1,
        "b_lines_zone8": 0,
    },
    "mdr_classification": {
        "categories_tested": 8,
        "categories_non_susceptible": 2,
        "non_susceptible_carbapenems": False,
        "non_susceptible_cephalosporins": False,
        "non_susceptible_fluoroquinolones": False,
        "non_susceptible_to_every_agent": False,
    },
    "cpap_adherence": {
        "nights_used": 30,
        "nights_over_4_hours": 18,
        "average_hours_per_night": 4.6,
        "ahi": 3.2,
    },
    # -- the intensive care ---------------------------------------------------
    "pbw_ardsnet": {
        "height_cm": 175,
        "sex": "male",
    },
    "ardsnet_low_vt": {
        "pbw_kg": 70.6,
        "plateau_pressure_cm_h2o": 28,
        "severe_dyspnoea": False,
    },
    "driving_pressure": {
        "tidal_volume_ml": 420,
        "plateau_pressure_cm_h2o": 30,
        "peep_cm_h2o": 8,
    },
    "static_compliance": {
        "tidal_volume_ml": 420,
        "plateau_pressure_cm_h2o": 30,
        "peep_cm_h2o": 8,
        "total_peep_measured": False,
    },
    "ltot_bts": {
        "pao2_kpa": 7.1,
        "haematocrit_percent": 56,
        "peripheral_oedema": False,
        "polycythaemia": True,
        "pulmonary_hypertension": False,
        "stable_copd": True,
    },
    "rapid_pleural": {
        "bun_mg_dl": 32,
        "age_years": 64,
        "purulence": True,
        "chest_source": True,
        "not_eating": False,
    },
    # -- the imaging and the asthma ------------------------------------------
    "fleischner_nodule": {
        "age_years": 58,
        "nodule_type": "solid",
        "nodule_size_mm": 7,
        "risk_factors": False,
    },
    "ppf_progression": {
        "fvc_measured_ml": 1800,
        "fvc_predicted_ml": 2400,
        "fvc_previous_measured_ml": 2100,
        "fvc_previous_predicted_ml": 2400,
        "dlco_measured": 12,
        "dlco_predicted": 18,
        "dlco_previous_measured": 16,
        "dlco_previous_predicted": 18,
        "ct_extent_percent": 30,
        "previous_ct_extent_percent": 20,
        "months_between": 11,
    },
    "asthma_biologic": {
        "eosinophils_per_ul": 320,
        "feno_ppb": 30,
        "total_ige_iu_ml": 300,
        "perennial_allergen": True,
    },
    # -- the reference values of the lung function tests ---------------------
    "dlco_gli2017": {
        "age_years": 45,
        "sex": "male",
        "height_cm": 175,
        "dlco_measured": 17.5,
        "haemoglobin_g_dl": 14.8,
    },
    "lung_volumes_gli2021": {
        "age_years": 45,
        "sex": "male",
        "height_cm": 175,
    },
    "spirometry_gli_global": {
        "age_years": 45,
        "sex": "male",
        "height_cm": 175,
    },
    "flow_reference_hankinson": {
        "age_years": 45,
        "sex": "male",
        "height_cm": 175,
        "ethnicity": "caucasian",
        "peak_flow_l_s": 7.2,
        "fef25_75_l_s": 2.4,
    },
}

#: The cases where a value was **not measured**. The rule has to report
#: the value as absent, never as zero, and the app has to show that.
MISSING_DATA_CASES: Dict[str, Dict[str, Any]] = {
    "psi-no-oxygen": {
        "score_id": "psi",
        "drop": ["pao2_mmhg", "spo2_percent"],
        "expectation": (
            "With neither PaO2 nor SpO2 entered the result is Indeterminate, "
            "not class I: the missing oxygen value is not a value of zero."
        ),
    },
    "lights-criteria-without-upper-limit": {
        "score_id": "lights_criteria",
        "drop": ["serum_ldh_upper_limit_iu_l"],
        "overrides": {
            "pleural_protein_g_dl": 0.4,
            "serum_protein_g_dl": 6.5,
            "pleural_ldh_iu_l": 30,
            "serum_ldh_iu_l": 200,
        },
        "expectation": (
            "The third criterion of Light's criteria is shown as not assessable "
            "and the fluid cannot be called a transudate on this data."
        ),
    },
    "gap-index-without-dlco": {
        "score_id": "gap_ipf",
        "drop": ["dlco_percent_predicted"],
        "expectation": (
            "The DLCO is a required input of the GAP index, so the rule refuses "
            "to compute it. The app reports the refusal; it does not compute the "
            "index without the component and it does not count the missing DLCO "
            "as normal."
        ),
    },
    "six-minute-walk-without-desaturation": {
        "score_id": "six_mwt",
        "drop": ["post_spo2"],
        "expectation": (
            "The walk distance was measured and the saturation after the walk was "
            "not, so the report states the distance and says nothing about "
            "desaturation."
        ),
    },
}


def _check_value(score_id: str, field: Dict[str, Any], value: Any) -> None:
    """Refuse a value the form of the instrument does not accept."""
    kind = field["type"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise SystemExit(f"{score_id}.{field['id']}: a boolean was expected")
        return
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SystemExit(f"{score_id}.{field['id']}: a number was expected")
        low = field.get("min")
        high = field.get("max")
        if low is not None and value < low:
            raise SystemExit(f"{score_id}.{field['id']}: {value} is below {low}")
        if high is not None and value > high:
            raise SystemExit(f"{score_id}.{field['id']}: {value} is above {high}")
        return
    if kind == "choice":
        options = [option["value"] for option in field.get("options", [])]
        if options and value not in options:
            raise SystemExit(
                f"{score_id}.{field['id']}: {value!r} is not one of {options}"
            )
        return
    raise SystemExit(f"{score_id}.{field['id']}: unknown input type {kind}")


def _inputs_for(score: Dict[str, Any]) -> Dict[str, Any]:
    """The placeholder inputs of one instrument, checked against its form."""
    score_id = score["id"]
    values = PLACEHOLDERS.get(score_id)
    if values is None:
        raise SystemExit(f"{score_id}: no placeholder values")
    field_ids = {field["id"] for field in score["inputs"]}
    missing = sorted(field_ids - set(values))
    if missing:
        raise SystemExit(f"{score_id}: no placeholder for {', '.join(missing)}")
    unknown = sorted(set(values) - field_ids)
    if unknown:
        raise SystemExit(f"{score_id}: placeholder for unknown input {', '.join(unknown)}")
    inputs = {}
    for field in score["inputs"]:
        value = values[field["id"]]
        _check_value(score_id, field, value)
        inputs[field["id"]] = value
    return inputs


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _inhaler_recording(path: Path) -> None:
    """A synthetic inhaler recording: three puffs and quiet between them."""
    rate = 16000
    duration = 12.0
    samples = int(rate * duration)
    audio = np.zeros(samples, dtype=np.float32)
    rng = np.random.default_rng(20261205)
    for start_s, length_s, gain in ((0.8, 0.9, 0.6), (4.5, 0.8, 0.5), (8.2, 1.0, 0.65)):
        start = int(start_s * rate)
        length = int(length_s * rate)
        envelope = np.exp(-np.linspace(0, 4, length))
        noise = rng.normal(0, 1, length)
        audio[start : start + length] = (noise * envelope * gain).astype(np.float32)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


PANELS = [
    {
        "panel": "breath",
        "title": "Breath Sounds",
        "file": "test-data/breath/breath_normal_1.wav",
        "options": {},
        "note": (
            "A generated recording. The classifier was trained on the paediatric "
            "SPRSound corpus and carries no clinical validation."
        ),
    },
    {
        "panel": "radiograph",
        "title": "X-Ray Imaging",
        "file": "test-data/radiograph/chest.dcm",
        "options": {},
        "note": (
            "A synthetic 12-bit chest radiograph. The viewer reads and windows "
            "the pixels with no model, so it is not behind the research switch."
        ),
    },
    {
        "panel": "cxr",
        "title": "Chest X-Ray",
        "file": "test-data/cxr-high-risk.png",
        "options": {},
        "note": (
            "A synthetic radiograph. Both chest X-ray models were trained on "
            "synthetic data and carry no clinical validation."
        ),
    },
    {
        "panel": "spirometry",
        "title": "Spirometry",
        "file": "test-data/spirometry/case_obstructive_declining.json",
        "options": {},
        "note": (
            "A synthetic flow-volume trace. The pattern model learned from "
            "synthetic traces and carries no clinical validation."
        ),
    },
    {
        "panel": "ct_emphysema",
        "title": "CT Emphysema",
        "file": "test-data/ct/emphysema/subject10_bottom.tiff",
        "options": {},
        "note": (
            "One labelled slice of the Copenhagen CT Emphysema Database, the "
            "cohort behind the validation of this model."
        ),
    },
    {
        "panel": "ct_quant",
        "title": "CT Quantification",
        "file": "test-data/ct/nsclc/LUNG1-001-chest.nii.gz",
        "options": {},
        "note": (
            "A chest CT with its voxel size in the NIfTI header, so the "
            "millilitres are measured and not guessed."
        ),
    },
    {
        "panel": "classical_cv",
        "title": "Classical CT Rules",
        "file": "test-data/ct/nsclc/LUNG1-001-chest.nii.gz",
        "options": {"analysis": "nodule"},
        "note": "The same CT, read by the published nodule and mass rules.",
    },
    {
        "panel": "prognostication",
        "title": "Survival Risk Stratification",
        "file": "test-data/ct/nsclc/LUNG1-001-chest.nii.gz",
        "options": {"age": 68, "gender": "male", "stage": "III"},
        "note": (
            "The same CT with the clinical context of one patient of the TCIA "
            "NSCLC-Radiomics cohort."
        ),
    },
    {
        "panel": "sleep_staging",
        "title": "Sleep Staging",
        "file": "test-data/sleep/SC4001E0-PSG-2h.edf",
        "options": {},
        "note": (
            "Two hours of one PSG recording of the Sleep-EDF cohort, the cohort "
            "behind the validation of this model."
        ),
    },
    {
        "panel": "adherence",
        "title": "Inhaler Adherence & Technique",
        "file": "test-data/adherence/inhaler-placeholder.wav",
        "options": {},
        "note": (
            "A synthetic recording with three puffs. The counts are sounds the "
            "model heard, not doses the patient inhaled."
        ),
    },
    {
        "panel": "fusion",
        "title": "Multimodal Fusion",
        "file": None,
        "options": {},
        "note": (
            "The fusion head of this build was never trained, so it reports no "
            "finding. The panel takes the results of the other panels."
        ),
    },
]


def main() -> int:
    scores = registry()
    score_dir = TEST_DATA / "clinical-scores"
    index = []
    expected: Dict[str, Any] = {}

    for score in scores:
        score_id = score["id"]
        inputs = _inputs_for(score)
        payload = {
            "score_id": score_id,
            "name": score["name"],
            "category": score["category"],
            "summary": score.get("summary", ""),
            "citation": score["citation"],
            "synthetic": True,
            "note": SYNTHETIC_NOTE,
            "inputs": inputs,
        }
        _write_json(score_dir / f"{score_id}.json", payload)
        result = compute_score(score_id, inputs)
        expected[score_id] = {
            "score": result.get("score"),
            "band": result.get("band"),
            "score_display": (result.get("extra") or {}).get("score_display"),
        }
        index.append(
            {
                "score_id": score_id,
                "name": score["name"],
                "category": score["category"],
                "citation": score["citation"],
                "file": f"test-data/clinical-scores/{score_id}.json",
            }
        )

    _write_json(
        score_dir / "index.json",
        {
            "note": (
                "One placeholder file per published instrument. The values are "
                "synthetic and are not measurements of a patient."
            ),
            "count": len(index),
            "instruments": index,
        },
    )
    _write_json(
        score_dir / "expected-results.json",
        {
            "note": (
                "What the local rule computes from the placeholder files in this "
                "folder. A test can compare the app against this."
            ),
            "results": expected,
        },
    )

    for name, case in MISSING_DATA_CASES.items():
        score = next(item for item in scores if item["id"] == case["score_id"])
        inputs = _inputs_for(score)
        inputs.update(case.get("overrides", {}))
        for field in score["inputs"]:
            if field["id"] in inputs:
                _check_value(score["id"], field, inputs[field["id"]])
        for dropped in case["drop"]:
            inputs.pop(dropped, None)
        expected_band = None
        expected_score = None
        expected_error = None
        try:
            result = compute_score(case["score_id"], inputs)
            expected_band = result.get("band")
            expected_score = result.get("score")
        except ValueError as exc:
            # A required input was not measured: the rule refuses to compute,
            # and the app has to show that refusal.
            expected_error = str(exc)
        _write_json(
            score_dir / "missing-data" / f"{name}.json",
            {
                "score_id": case["score_id"],
                "name": score["name"],
                "synthetic": True,
                "note": SYNTHETIC_NOTE,
                "not_measured": case["drop"],
                "expectation": case["expectation"],
                "expected_outcome": "refused" if expected_error else "computed",
                "expected_band": expected_band,
                "expected_score": expected_score,
                "expected_error": expected_error,
                "inputs": inputs,
            },
        )

    _inhaler_recording(TEST_DATA / "adherence" / "inhaler-placeholder.wav")

    _write_json(
        TEST_DATA / "demo" / "patient.json",
        {
            "patient_id": "DEMO-PAT-001",
            "age": 68,
            "sex": "male",
            "height_cm": 172.0,
            "weight_kg": 78.0,
            "note": SYNTHETIC_NOTE,
        },
    )

    _write_json(
        TEST_DATA / "demo" / "panels.json",
        {
            "note": (
                "The placeholder input of every panel of the app. The file path "
                "is relative to the root of the repository."
            ),
            "panels": PANELS,
        },
    )

    print(f"wrote {len(index)} instrument placeholders to {score_dir}")
    print(f"wrote {len(MISSING_DATA_CASES)} missing-data cases")
    print(f"wrote the panel manifest for {len(PANELS)} panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
