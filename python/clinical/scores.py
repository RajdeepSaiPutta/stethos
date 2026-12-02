"""The scores a respiratory clinician computes at the bedside.

Every function in this module is a **published rule**, not a model. The
inputs are validated, the points of every component are returned, and
the band is the one the authors of the score published. Nothing here
decides a treatment: a band says what the derivation cohort showed, and
the clinician decides.

The module is deliberately free of NumPy, torch and the model registry.
It runs in the sidecar, in the report builder and in the tests without
loading a single weight.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

__all__ = ["CATEGORIES", "SCORE_IDS", "compute", "registry", "score_spec"]


CATEGORIES = [
    "Pneumonia",
    "COPD",
    "Asthma",
    "Sleep",
    "Pulmonary embolism",
    "Interstitial lung disease",
    "Gas exchange",
    "Function",
    "Prognosis",
]


# ---------------------------------------------------------------------------
# input helpers
# ---------------------------------------------------------------------------


def _input(
    input_id: str,
    label: str,
    kind: str,
    *,
    unit: str = "",
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    step: float = 1,
    options: Optional[List[Dict[str, str]]] = None,
    help_text: str = "",
    optional: bool = False,
    default: Any = None,
) -> Dict[str, Any]:
    """Describe one field of the form the app draws."""
    field: Dict[str, Any] = {
        "id": input_id,
        "label": label,
        "type": kind,
        "unit": unit,
        "help": help_text,
        "optional": optional,
    }
    if minimum is not None:
        field["min"] = minimum
    if maximum is not None:
        field["max"] = maximum
    if kind == "number":
        field["step"] = step
    if options is not None:
        field["options"] = options
    if default is not None:
        field["default"] = default
    return field


def _number(
    input_id: str,
    label: str,
    *,
    unit: str = "",
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    step: float = 1,
    help_text: str = "",
    optional: bool = False,
    default: Any = None,
) -> Dict[str, Any]:
    return _input(
        input_id,
        label,
        "number",
        unit=unit,
        minimum=minimum,
        maximum=maximum,
        step=step,
        help_text=help_text,
        optional=optional,
        default=default,
    )


def _bool(input_id: str, label: str, *, help_text: str = "") -> Dict[str, Any]:
    return _input(input_id, label, "bool", help_text=help_text)


def _choice(
    input_id: str,
    label: str,
    options: List[Dict[str, str]],
    *,
    help_text: str = "",
    default: Optional[str] = None,
) -> Dict[str, Any]:
    return _input(
        input_id,
        label,
        "choice",
        options=options,
        help_text=help_text,
        default=default,
    )


def _missing(inputs: Dict[str, Any], input_id: str) -> bool:
    return inputs.get(input_id) is None or (
        isinstance(inputs.get(input_id), str) and not str(inputs[input_id]).strip()
    )


def _num(
    inputs: Dict[str, Any],
    input_id: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    required: bool = True,
) -> Optional[float]:
    value = inputs.get(input_id)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ValueError(f"{input_id} is required")
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{input_id} must be a number")
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{input_id} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{input_id} must be at least {minimum:g}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{input_id} must be at most {maximum:g}")
    return number


def _int(
    inputs: Dict[str, Any],
    input_id: str,
    *,
    minimum: int = 0,
    maximum: int = 100,
    required: bool = True,
) -> Optional[int]:
    number = _num(
        inputs, input_id, minimum=minimum, maximum=maximum, required=required
    )
    return None if number is None else int(round(number))


def _flag(inputs: Dict[str, Any], input_id: str, *, required: bool = True) -> bool:
    value = inputs.get(input_id)
    if value is None:
        if required:
            raise ValueError(f"{input_id} is required")
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "y", "1", "present"):
            return True
        if lowered in ("false", "no", "n", "0", "absent"):
            return False
    raise ValueError(f"{input_id} must be true or false")


def _choice_value(
    inputs: Dict[str, Any], input_id: str, allowed: List[str]
) -> str:
    value = inputs.get(input_id)
    if value is None or not str(value).strip():
        raise ValueError(f"{input_id} is required")
    text = str(value).strip().lower()
    if text not in allowed:
        raise ValueError(f"{input_id} must be one of {', '.join(allowed)}")
    return text


def _fmt(value: float) -> float | int:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return round(float(value), 2)


def _band(
    score: float,
    bands: List[tuple],
) -> tuple:
    """Return ``(label, detail)`` for the first band the score falls in.

    A band is ``(upper_inclusive, label, detail)``; the last band has no
    upper bound and catches everything above it.
    """
    for upper, label, detail in bands:
        if upper is None or score <= upper:
            return label, detail
    return bands[-1][1], bands[-1][2]


def _result(
    score_id: str,
    *,
    score: Optional[float],
    band: str,
    detail: str,
    components: List[Dict[str, Any]],
    inputs: Dict[str, Any],
    notes: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    spec = _SPECS[score_id]
    result: Dict[str, Any] = {
        "id": score_id,
        "name": spec["name"],
        "category": spec["category"],
        "available": True,
        "score": None if score is None else _fmt(score),
        "score_display": (
            "—"
            if score is None
            else f"{_fmt(score)} / {_fmt(float(spec['max_score']))}"
        ),
        "max_score": spec["max_score"],
        "band": band,
        "detail": detail,
        "components": components,
        "inputs": inputs,
        "notes": notes or [],
        "citation": spec["citation"],
    }
    if extra:
        result.update(extra)
    return result


# ---------------------------------------------------------------------------
# Pneumonia
# ---------------------------------------------------------------------------


def _curb65(inputs: Dict[str, Any]) -> Dict[str, Any]:
    components = [
        {"label": "Confusion", "points": 1 if _flag(inputs, "confusion") else 0},
        {"label": "Urea > 7 mmol/L", "points": 1 if _flag(inputs, "urea_gt_7") else 0},
        {"label": "Respiratory rate ≥ 30/min", "points": 1 if _flag(inputs, "rr_ge_30") else 0},
        {"label": "SBP < 90 or DBP ≤ 60 mmHg", "points": 1 if _flag(inputs, "hypotension") else 0},
        {"label": "Age ≥ 65 years", "points": 1 if _flag(inputs, "age_ge_65") else 0},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (1, "low", "0–1: low risk. The derivation cohort supports outpatient management."),
            (2, "moderate", "2: consider hospital assessment."),
            (None, "high", "3–5: severe. Hospital assessment, and assess for intensive care."),
        ],
    )
    return _result(
        "curb65",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "Urea 7 mmol/L is a blood urea nitrogen of about 19 mg/dL.",
            "The score describes a risk band. It is not an order to admit or discharge.",
        ],
    )


def _crb65(inputs: Dict[str, Any]) -> Dict[str, Any]:
    components = [
        {"label": "Confusion", "points": 1 if _flag(inputs, "confusion") else 0},
        {"label": "Respiratory rate ≥ 30/min", "points": 1 if _flag(inputs, "rr_ge_30") else 0},
        {"label": "SBP < 90 or DBP ≤ 60 mmHg", "points": 1 if _flag(inputs, "hypotension") else 0},
        {"label": "Age ≥ 65 years", "points": 1 if _flag(inputs, "age_ge_65") else 0},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (0, "low", "0: low risk. The derivation cohort supports outpatient management."),
            (2, "intermediate", "1–2: consider hospital assessment."),
            (None, "high", "3–4: severe. Hospital assessment."),
        ],
    )
    return _result(
        "crb65",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=["CRB-65 is the version of CURB-65 that does not need a urea result."],
    )


# ---------------------------------------------------------------------------
# COPD
# ---------------------------------------------------------------------------


def _bode(inputs: Dict[str, Any]) -> Dict[str, Any]:
    bmi = _num(inputs, "bmi", minimum=5, maximum=80)
    fev1 = _num(inputs, "fev1_percent_predicted", minimum=1, maximum=150)
    mmrc = _int(inputs, "mmrc", minimum=0, maximum=4)
    distance = _num(inputs, "six_minute_walk_m", minimum=0, maximum=1200)

    bmi_points = 0 if bmi > 21 else 1
    if fev1 >= 65:
        fev1_points = 0
    elif fev1 >= 50:
        fev1_points = 1
    elif fev1 >= 36:
        fev1_points = 2
    else:
        fev1_points = 3
    mmrc_points = 0 if mmrc <= 1 else (1 if mmrc == 2 else (2 if mmrc == 3 else 3))
    if distance >= 350:
        distance_points = 0
    elif distance >= 250:
        distance_points = 1
    elif distance >= 150:
        distance_points = 2
    else:
        distance_points = 3

    components = [
        {"label": "BMI ≤ 21 kg/m²", "points": bmi_points, "detail": f"BMI {_fmt(bmi)}"},
        {"label": "FEV₁ % predicted", "points": fev1_points, "detail": f"{_fmt(fev1)} %"},
        {"label": "mMRC dyspnoea", "points": mmrc_points, "detail": f"grade {mmrc}"},
        {"label": "6-minute walk distance", "points": distance_points, "detail": f"{_fmt(distance)} m"},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (2, "Q1", "Quartile 1 (0–2). Four-year survival in the derivation cohort was about 80 %."),
            (4, "Q2", "Quartile 2 (3–4). Four-year survival in the derivation cohort was about 67 %."),
            (6, "Q3", "Quartile 3 (5–6). Four-year survival in the derivation cohort was about 57 %."),
            (None, "Q4", "Quartile 4 (7–10). Four-year survival in the derivation cohort was about 36 %."),
        ],
    )
    return _result(
        "bode",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The survival figures are those of the derivation cohort and are not a prediction for this patient.",
        ],
    )


def _gold_grade(inputs: Dict[str, Any]) -> Dict[str, Any]:
    fev1 = _num(inputs, "fev1_percent_predicted", minimum=1, maximum=150)
    ratio = _num(inputs, "fev1_fvc_ratio_percent", minimum=1, maximum=150, required=False)

    if fev1 >= 80:
        grade, detail = "GOLD 1", "GOLD 1 — mild airflow limitation (FEV₁ ≥ 80 % predicted)."
    elif fev1 >= 50:
        grade, detail = "GOLD 2", "GOLD 2 — moderate airflow limitation (FEV₁ 50–79 % predicted)."
    elif fev1 >= 30:
        grade, detail = "GOLD 3", "GOLD 3 — severe airflow limitation (FEV₁ 30–49 % predicted)."
    else:
        grade, detail = "GOLD 4", "GOLD 4 — very severe airflow limitation (FEV₁ < 30 % predicted)."

    notes = ["The grade is read from the post-bronchodilator FEV₁."]
    if ratio is not None:
        if ratio < 70:
            notes.append("The FEV₁/FVC ratio is below 0.70, which meets the GOLD definition of airflow obstruction.")
        else:
            notes.append(
                "The FEV₁/FVC ratio is 0.70 or above, so the GOLD definition of airflow obstruction is not met; the grade still describes the FEV₁."
            )
    return _result(
        "gold_grade",
        score=fev1,
        band=grade,
        detail=detail,
        components=[
            {"label": "FEV₁ % predicted", "points": None, "detail": f"{_fmt(fev1)} %"},
            *(
                [{"label": "FEV₁/FVC", "points": None, "detail": f"{_fmt(ratio)} %"}]
                if ratio is not None
                else []
            ),
        ],
        inputs=inputs,
        notes=notes,
        extra={"score_unit": "% predicted"},
    )


def _gold_abe(inputs: Dict[str, Any]) -> Dict[str, Any]:
    moderate = _int(inputs, "moderate_exacerbations", minimum=0, maximum=50)
    hospitalised = _flag(inputs, "hospitalised_exacerbation")
    cat = _num(inputs, "cat", minimum=0, maximum=40, required=False)
    mmrc = _int(inputs, "mmrc", minimum=0, maximum=4, required=False)

    if cat is None and mmrc is None:
        raise ValueError("a symptom measure is required: CAT or mMRC")

    if hospitalised or moderate >= 2:
        group = "E"
        detail = (
            "Group E — at least one exacerbation leading to hospitalisation, "
            "or two or more moderate exacerbations in the past year."
        )
    else:
        more_symptoms = (cat is not None and cat >= 20) or (
            mmrc is not None and mmrc >= 2
        )
        group = "B" if more_symptoms else "A"
        detail = (
            "Group B — 0–1 moderate exacerbations and more symptoms (CAT ≥ 20 or mMRC ≥ 2)."
            if more_symptoms
            else "Group A — 0–1 moderate exacerbations and fewer symptoms (CAT < 20 and mMRC < 2)."
        )

    components = [
        {"label": "Moderate exacerbations in the past year", "points": None, "detail": str(moderate)},
        {"label": "Exacerbation with hospitalisation", "points": None, "detail": "yes" if hospitalised else "no"},
    ]
    if cat is not None:
        components.append({"label": "CAT", "points": None, "detail": f"{_fmt(cat)} / 40"})
    if mmrc is not None:
        components.append({"label": "mMRC", "points": None, "detail": f"grade {mmrc}"})

    notes = [
        "GOLD ABE replaces the old A/B/C/D grouping: exacerbation risk alone decides group E.",
        "The group describes the patient's current state. It is not an inhaler prescription.",
    ]
    return _result(
        "gold_abe",
        score=None,
        band=group,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=notes,
    )


def _mmrc(inputs: Dict[str, Any]) -> Dict[str, Any]:
    grade = _int(inputs, "mmrc", minimum=0, maximum=4)
    descriptors = {
        0: "Breathless only with strenuous exercise.",
        1: "Short of breath when hurrying on level ground or walking up a slight hill.",
        2: "Walks slower than people of the same age on level ground, or stops for breath when walking at own pace.",
        3: "Stops for breath after walking about 100 metres or after a few minutes on level ground.",
        4: "Too breathless to leave the house, or breathless when dressing or undressing.",
    }
    band, detail = _band(
        grade,
        [
            (1, "0–1", "Fewer symptoms; GOLD group A or B symptom criterion (mMRC < 2) is not met at 0–1."),
            (None, "2–4", "More symptoms; the GOLD symptom criterion (mMRC ≥ 2) is met."),
        ],
    )
    return _result(
        "mmrc",
        score=grade,
        band=band,
        detail=f"{descriptors[grade]} {detail}",
        components=[{"label": f"mMRC grade {grade}", "points": grade, "detail": descriptors[grade]}],
        inputs=inputs,
    )


def _cat(inputs: Dict[str, Any]) -> Dict[str, Any]:
    labels = [
        "I am not limited at all / I am very limited",
        "My cough is not troublesome / My cough is very troublesome",
        "I have no phlegm / My chest is full of phlegm",
        "My chest does not feel tight / My chest feels very tight",
        "I am not breathless on stairs / I am very breathless on stairs",
        "I am not limited at home / I am very limited at home",
        "I sleep soundly / I do not sleep soundly because of my breathing",
        "I have lots of energy / I have no energy at all",
    ]
    components = []
    total = 0
    for index, label in enumerate(labels, start=1):
        value = _int(inputs, f"cat{index}", minimum=0, maximum=5)
        total += value
        components.append({"label": label, "points": value})
    band, detail = _band(
        total,
        [
            (9, "low", "0–9: low impact of COPD on health status."),
            (19, "medium", "10–19: medium impact."),
            (29, "high", "20–29: high impact."),
            (None, "very high", "30–40: very high impact."),
        ],
    )
    return _result(
        "cat",
        score=total,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=["Each item is scored 0–5; the eight items sum to 0–40."],
    )


def _decaf(inputs: Dict[str, Any]) -> Dict[str, Any]:
    emrcd = _choice_value(inputs, "emrcd", ["1-4", "5a", "5b"])
    emrcd_points = {"1-4": 0, "5a": 1, "5b": 2}[emrcd]
    components = [
        {"label": "eMRCD dyspnoea", "points": emrcd_points, "detail": emrcd},
        {"label": "Eosinopenia < 0.05 × 10⁹/L", "points": 1 if _flag(inputs, "eosinopenia") else 0},
        {"label": "Consolidation on chest radiograph", "points": 1 if _flag(inputs, "consolidation") else 0},
        {"label": "Acidosis pH < 7.30", "points": 1 if _flag(inputs, "acidosis") else 0},
        {"label": "Atrial fibrillation", "points": 1 if _flag(inputs, "atrial_fibrillation") else 0},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (1, "low", "0–1: low risk of in-hospital death in the derivation cohort."),
            (2, "intermediate", "2: intermediate risk."),
            (None, "high", "3–6: high risk; the derivation cohort supports escalation of care."),
        ],
    )
    return _result(
        "decaf",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The eMRCD scale is the extended MRC dyspnoea scale used in the DECAF derivation.",
            "The score applies to an acute exacerbation of COPD, not to stable disease.",
        ],
    )


# ---------------------------------------------------------------------------
# Asthma and sleep
# ---------------------------------------------------------------------------


def _act(inputs: Dict[str, Any]) -> Dict[str, Any]:
    items = [
        "Activity limitation in the past 4 weeks",
        "Shortness of breath in the past 4 weeks",
        "Night waking or early waking because of asthma",
        "Reliever use in the past 4 weeks",
        "Self-rated asthma control",
    ]
    components = []
    total = 0
    for index, label in enumerate(items, start=1):
        value = _int(inputs, f"act{index}", minimum=1, maximum=5)
        total += value
        components.append({"label": label, "points": value})
    band, detail = _band(
        total,
        [
            (15, "very poorly controlled", "5–15: very poorly controlled asthma."),
            (19, "not well controlled", "16–19: not well controlled asthma."),
            (None, "well controlled", "20–25: well controlled asthma."),
        ],
    )
    return _result(
        "act",
        score=total,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "Each item is scored 1–5; the five items sum to 5–25.",
            "The bands are the ones of GINA: a score of 20 or more is "
            "well controlled, 16–19 is not well controlled and 5–15 is "
            "very poorly controlled.",
        ],
    )


def _stop_bang(inputs: Dict[str, Any]) -> Dict[str, Any]:
    components = [
        {"label": "Snoring loudly", "points": 1 if _flag(inputs, "snoring") else 0},
        {"label": "Tired or sleepy during the day", "points": 1 if _flag(inputs, "tired") else 0},
        {"label": "Observed apnoea or choking", "points": 1 if _flag(inputs, "observed_apnoea") else 0},
        {"label": "Pressure — hypertension", "points": 1 if _flag(inputs, "hypertension") else 0},
        {"label": "BMI > 35 kg/m²", "points": 1 if _flag(inputs, "bmi_gt_35") else 0},
        {"label": "Age > 50 years", "points": 1 if _flag(inputs, "age_gt_50") else 0},
        {"label": "Neck circumference > 40 cm", "points": 1 if _flag(inputs, "neck_gt_40") else 0},
        {"label": "Gender male", "points": 1 if _flag(inputs, "male") else 0},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (2, "low", "0–2: low risk of obstructive sleep apnoea."),
            (4, "intermediate", "3–4: intermediate risk."),
            (None, "high", "5–8: high risk."),
        ],
    )
    return _result(
        "stop_bang",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "In the perioperative setting a score of 3 or more is often treated as high risk.",
            "STOP-BANG is a screening score; it does not diagnose sleep apnoea.",
        ],
    )


def _epworth(inputs: Dict[str, Any]) -> Dict[str, Any]:
    items = [
        "Sitting and reading",
        "Watching television",
        "Sitting inactive in a public place",
        "As a passenger in a car for an hour without a break",
        "Lying down to rest in the afternoon",
        "Sitting and talking to someone",
        "Sitting quietly after a lunch without alcohol",
        "In a car, while stopped for a few minutes in traffic",
    ]
    components = []
    total = 0
    for index, label in enumerate(items, start=1):
        value = _int(inputs, f"ess{index}", minimum=0, maximum=3)
        total += value
        components.append({"label": label, "points": value})
    band, detail = _band(
        total,
        [
            (10, "normal", "0–10: normal daytime sleepiness."),
            (12, "mild", "11–12: mild excessive daytime sleepiness."),
            (15, "moderate", "13–15: moderate excessive daytime sleepiness."),
            (None, "severe", "16–24: severe excessive daytime sleepiness."),
        ],
    )
    return _result(
        "epworth",
        score=total,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=["Each situation is scored 0–3; the eight items sum to 0–24."],
    )


# ---------------------------------------------------------------------------
# Pulmonary embolism
# ---------------------------------------------------------------------------


def _wells_pe(inputs: Dict[str, Any]) -> Dict[str, Any]:
    components = [
        {"label": "Clinical signs of DVT", "points": 3.0 if _flag(inputs, "clinical_signs_dvt") else 0.0},
        {"label": "PE more likely than an alternative diagnosis", "points": 3.0 if _flag(inputs, "pe_more_likely") else 0.0},
        {"label": "Heart rate > 100/min", "points": 1.5 if _flag(inputs, "heart_rate_gt_100") else 0.0},
        {"label": "Immobilisation ≥ 3 days or surgery within 4 weeks", "points": 1.5 if _flag(inputs, "immobilisation_or_surgery") else 0.0},
        {"label": "Previous DVT or PE", "points": 1.5 if _flag(inputs, "previous_vte") else 0.0},
        {"label": "Haemoptysis", "points": 1.0 if _flag(inputs, "haemoptysis") else 0.0},
        {"label": "Malignancy", "points": 1.0 if _flag(inputs, "malignancy") else 0.0},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (1.5, "low", "0–1.5: low probability (three-tier model)."),
            (6.0, "moderate", "2–6: moderate probability (three-tier model)."),
            (None, "high", "> 6: high probability (three-tier model)."),
        ],
    )
    tier = "PE unlikely (≤ 4)" if score <= 4 else "PE likely (> 4)"
    return _result(
        "wells_pe",
        score=score,
        band=band,
        detail=f"{detail} Two-tier model: {tier}.",
        components=components,
        inputs=inputs,
        notes=[
            "The score estimates the pretest probability of pulmonary embolism.",
            "PERC can rule out PE only when the pretest probability is low.",
        ],
        extra={"two_tier": "unlikely" if score <= 4 else "likely"},
    )


def _perc(inputs: Dict[str, Any]) -> Dict[str, Any]:
    criteria = [
        ("age_ge_50", "Age ≥ 50 years"),
        ("heart_rate_ge_100", "Heart rate ≥ 100/min"),
        ("spo2_lt_95", "SpO₂ < 95 % on room air"),
        ("haemoptysis", "Haemoptysis"),
        ("oestrogen_use", "Oestrogen use"),
        ("prior_vte", "Prior DVT or PE"),
        ("unilateral_leg_swelling", "Unilateral leg swelling"),
        ("surgery_trauma_4wk", "Surgery or trauma requiring hospitalisation within 4 weeks"),
    ]
    components = []
    present = 0
    for input_id, label in criteria:
        found = _flag(inputs, input_id)
        present += 1 if found else 0
        components.append({"label": label, "points": 1 if found else 0})
    if present == 0:
        band = "PERC negative"
        detail = (
            "All eight criteria are absent. In a patient whose pretest probability "
            "is below 15 %, PE is effectively excluded and no D-dimer is needed."
        )
    else:
        band = "PERC positive"
        detail = f"{present} criterion/criteria present; the rule does not exclude PE."
    return _result(
        "perc",
        score=present,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=["PERC is a rule-out rule, not a rule-in test."],
    )


# ---------------------------------------------------------------------------
# Interstitial lung disease
# ---------------------------------------------------------------------------


def _gap_ipf(inputs: Dict[str, Any]) -> Dict[str, Any]:
    sex = _choice_value(inputs, "sex", ["female", "male"])
    age = _num(inputs, "age", minimum=18, maximum=110)
    fvc = _num(inputs, "fvc_percent_predicted", minimum=1, maximum=150)
    dlco = _num(inputs, "dlco_percent_predicted", minimum=1, maximum=150)

    gender_points = 1 if sex == "male" else 0
    if age <= 60:
        age_points = 0
    elif age <= 65:
        age_points = 1
    else:
        age_points = 2
    if fvc > 75:
        fvc_points = 0
    elif fvc >= 50:
        fvc_points = 1
    else:
        fvc_points = 2
    if dlco > 55:
        dlco_points = 0
    elif dlco >= 36:
        dlco_points = 1
    else:
        dlco_points = 2

    components = [
        {"label": "Gender male", "points": gender_points, "detail": sex},
        {"label": "Age", "points": age_points, "detail": f"{_fmt(age)} years"},
        {"label": "FVC % predicted", "points": fvc_points, "detail": f"{_fmt(fvc)} %"},
        {"label": "DLCO % predicted", "points": dlco_points, "detail": f"{_fmt(dlco)} %"},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (3, "Stage I", "Stage I (0–3). Median survival in the derivation cohort was about 68 months."),
            (5, "Stage II", "Stage II (4–5). Median survival in the derivation cohort was about 30 months."),
            (None, "Stage III", "Stage III (6–8). Median survival in the derivation cohort was about 12 months."),
        ],
    )
    return _result(
        "gap_ipf",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The GAP index was derived in idiopathic pulmonary fibrosis; it is not validated for every fibrotic disease.",
            "The survival figures are cohort medians, not a prediction for this patient.",
        ],
    )


# ---------------------------------------------------------------------------
# Gas exchange
# ---------------------------------------------------------------------------


def _abg(inputs: Dict[str, Any]) -> Dict[str, Any]:
    ph = _num(inputs, "ph", minimum=6.5, maximum=8.0)
    paco2 = _num(inputs, "paco2_mmhg", minimum=5, maximum=150)
    hco3 = _num(inputs, "hco3_mmol_l", minimum=1, maximum=60)
    pao2 = _num(inputs, "pao2_mmhg", minimum=10, maximum=700)
    fio2 = _num(inputs, "fio2", minimum=0.21, maximum=100.0, required=False)
    fio2 = 0.21 if fio2 is None else (fio2 / 100 if fio2 > 1 else fio2)
    age = _num(inputs, "age", minimum=0, maximum=120, required=False)
    barometric = _num(
        inputs, "barometric_pressure_mmhg", minimum=400, maximum=800, required=False
    )
    barometric = 760.0 if barometric is None else barometric

    acidemia = ph < 7.35
    alkalemia = ph > 7.45
    respiratory_acidosis = paco2 > 45
    respiratory_alkalosis = paco2 < 35
    metabolic_acidosis = hco3 < 22
    metabolic_alkalosis = hco3 > 26

    notes: List[str] = []
    components = [
        {"label": "pH", "points": None, "detail": f"{ph:.2f}"},
        {"label": "PaCO₂", "points": None, "detail": f"{paco2:.1f} mmHg"},
        {"label": "HCO₃⁻", "points": None, "detail": f"{hco3:.1f} mmol/L"},
        {"label": "PaO₂", "points": None, "detail": f"{pao2:.1f} mmHg"},
        {"label": "FiO₂", "points": None, "detail": f"{fio2 * 100:.0f} %"},
    ]

    if not acidemia and not alkalemia:
        if respiratory_acidosis and metabolic_alkalosis:
            primary = "Compensated respiratory acidosis (or mixed disorder)"
            detail = "The pH is in the normal range with a raised PaCO₂ and a raised HCO₃⁻."
        elif respiratory_alkalosis and metabolic_acidosis:
            primary = "Compensated respiratory alkalosis (or mixed disorder)"
            detail = "The pH is in the normal range with a low PaCO₂ and a low HCO₃⁻."
        elif respiratory_acidosis:
            primary = "Respiratory acidosis"
            detail = "The pH is normal but the PaCO₂ is raised; a fully compensated respiratory acidosis is likely."
        elif respiratory_alkalosis:
            primary = "Respiratory alkalosis"
            detail = "The pH is normal but the PaCO₂ is low; a fully compensated respiratory alkalosis is likely."
        elif metabolic_acidosis:
            primary = "Metabolic acidosis"
            detail = "The pH is normal but the HCO₃⁻ is low; a fully compensated metabolic acidosis is likely."
        elif metabolic_alkalosis:
            primary = "Metabolic alkalosis"
            detail = "The pH is normal but the HCO₃⁻ is raised; a fully compensated metabolic alkalosis is likely."
        else:
            primary = "Normal acid–base balance"
            detail = "pH, PaCO₂ and HCO₃⁻ are all within their reference ranges."
    elif acidemia and respiratory_acidosis and metabolic_acidosis:
        primary = "Mixed respiratory and metabolic acidosis"
        detail = "Acidaemia with both a raised PaCO₂ and a low HCO₃⁻."
    elif acidemia and respiratory_acidosis:
        acute_expected = 24 + 0.1 * (paco2 - 40)
        chronic_expected = 24 + 0.35 * (paco2 - 40)
        if hco3 < acute_expected - 2:
            primary = "Respiratory acidosis with a superimposed metabolic acidosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) is below the acute compensation "
                f"({acute_expected:.1f} mmol/L); a metabolic acidosis is also present."
            )
        elif hco3 > chronic_expected + 2:
            primary = "Respiratory acidosis with a superimposed metabolic alkalosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) is above the chronic compensation "
                f"({chronic_expected:.1f} mmol/L); a metabolic alkalosis is also present."
            )
        elif abs(hco3 - chronic_expected) <= abs(hco3 - acute_expected):
            primary = "Chronic respiratory acidosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) matches chronic compensation "
                f"({chronic_expected:.1f} mmol/L)."
            )
            notes.append("Chronic respiratory acidosis is expected in stable hypercapnic COPD.")
        else:
            primary = "Acute respiratory acidosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) matches acute compensation "
                f"({acute_expected:.1f} mmol/L); the renal response has not had time to develop."
            )
    elif acidemia and metabolic_acidosis:
        expected_paco2 = 1.5 * hco3 + 8
        if paco2 < expected_paco2 - 2:
            primary = "Metabolic acidosis with a superimposed respiratory alkalosis"
            detail = (
                f"Winter's formula predicts a PaCO₂ of {expected_paco2:.1f} ± 2 mmHg; "
                f"the measured {paco2:.1f} mmHg is lower, so a respiratory alkalosis is also present."
            )
        elif paco2 > expected_paco2 + 2:
            primary = "Metabolic acidosis with a superimposed respiratory acidosis"
            detail = (
                f"Winter's formula predicts a PaCO₂ of {expected_paco2:.1f} ± 2 mmHg; "
                f"the measured {paco2:.1f} mmHg is higher, so a respiratory acidosis is also present."
            )
        else:
            primary = "Metabolic acidosis with appropriate respiratory compensation"
            detail = (
                f"Winter's formula predicts a PaCO₂ of {expected_paco2:.1f} ± 2 mmHg and the "
                f"measured value is {paco2:.1f} mmHg."
            )
    elif acidemia:
        primary = "Acidaemia without a clear primary disorder"
        detail = "The pH is low but neither the PaCO₂ nor the HCO₃⁻ is outside its reference range; re-check the sample."
    elif alkalemia and respiratory_alkalosis and metabolic_alkalosis:
        primary = "Mixed respiratory and metabolic alkalosis"
        detail = "Alkalaemia with both a low PaCO₂ and a raised HCO₃⁻."
    elif alkalemia and respiratory_alkalosis:
        acute_expected = 24 - 0.2 * (40 - paco2)
        chronic_expected = 24 - 0.4 * (40 - paco2)
        if hco3 < acute_expected - 2:
            primary = "Respiratory alkalosis with a superimposed metabolic acidosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) is below the acute compensation "
                f"({acute_expected:.1f} mmol/L); a metabolic acidosis is also present."
            )
        elif hco3 > 26:
            primary = "Respiratory alkalosis with a superimposed metabolic alkalosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) is raised above the reference range; a metabolic alkalosis is also present."
            )
        elif abs(hco3 - chronic_expected) <= abs(hco3 - acute_expected):
            primary = "Chronic respiratory alkalosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) matches chronic compensation "
                f"({chronic_expected:.1f} mmol/L)."
            )
        else:
            primary = "Acute respiratory alkalosis"
            detail = (
                f"The HCO₃⁻ ({hco3:.1f}) matches acute compensation "
                f"({acute_expected:.1f} mmol/L)."
            )
    elif alkalemia and metabolic_alkalosis:
        expected_paco2 = 0.7 * hco3 + 21
        if paco2 < expected_paco2 - 2:
            primary = "Metabolic alkalosis with a superimposed respiratory alkalosis"
            detail = (
                f"The expected PaCO₂ is {expected_paco2:.1f} ± 2 mmHg; the measured "
                f"{paco2:.1f} mmHg is lower, so a respiratory alkalosis is also present."
            )
        elif paco2 > expected_paco2 + 2:
            primary = "Metabolic alkalosis with a superimposed respiratory acidosis"
            detail = (
                f"The expected PaCO₂ is {expected_paco2:.1f} ± 2 mmHg; the measured "
                f"{paco2:.1f} mmHg is higher, so a respiratory acidosis is also present."
            )
        else:
            primary = "Metabolic alkalosis with appropriate respiratory compensation"
            detail = (
                f"The expected PaCO₂ is {expected_paco2:.1f} ± 2 mmHg and the measured value "
                f"is {paco2:.1f} mmHg."
            )
    else:
        primary = "Alkalaemia without a clear primary disorder"
        detail = "The pH is high but neither the PaCO₂ nor the HCO₃⁻ is outside its reference range; re-check the sample."

    # Alveolar gas equation and the gradients that follow from it.
    alveolar_oxygen = fio2 * (barometric - 47) - paco2 / 0.8
    aa_gradient = alveolar_oxygen - pao2
    pf_ratio = pao2 / fio2
    components.extend(
        [
            {"label": "Alveolar PO₂ (PAO₂)", "points": None, "detail": f"{alveolar_oxygen:.1f} mmHg"},
            {"label": "A–a gradient", "points": None, "detail": f"{aa_gradient:.1f} mmHg"},
            {"label": "PaO₂/FiO₂ ratio", "points": None, "detail": f"{pf_ratio:.0f} mmHg"},
        ]
    )
    if age is not None:
        predicted_gradient = age / 4 + 4
        components.append(
            {
                "label": "Age-predicted A–a gradient",
                "points": None,
                "detail": f"{predicted_gradient:.1f} mmHg",
            }
        )
        if aa_gradient > predicted_gradient:
            notes.append(
                f"The A–a gradient ({aa_gradient:.1f} mmHg) is above the age-predicted "
                f"value ({predicted_gradient:.1f} mmHg), which points to a problem with "
                "oxygen transfer rather than with ventilation alone."
            )
    if pf_ratio <= 300:
        notes.append(
            "A PaO₂/FiO₂ ratio of 300 mmHg or less meets the oxygenation criterion of "
            "the Berlin definition of ARDS when PEEP is at least 5 cmH₂O and the "
            "infiltrates are not fully explained by cardiac failure."
        )
    notes.append(
        "The alveolar gas equation uses a barometric pressure of "
        f"{barometric:.0f} mmHg (sea level unless the altitude was entered)."
    )

    return _result(
        "abg",
        score=None,
        band=primary,
        detail=detail,
        components=components,
        inputs={**inputs, "fio2": fio2},
        notes=notes,
        extra={
            "primary_disorder": primary,
            "aa_gradient_mmhg": round(aa_gradient, 1),
            "pf_ratio_mmhg": round(pf_ratio, 0),
            "alveolar_oxygen_mmhg": round(alveolar_oxygen, 1),
        },
    )


def _dlco_severity(inputs: Dict[str, Any]) -> Dict[str, Any]:
    percent = _num(inputs, "dlco_percent_predicted", minimum=1, maximum=150)
    z_score = _num(inputs, "dlco_z_score", minimum=-10, maximum=5, required=False)
    kco = _num(inputs, "kco_percent_predicted", minimum=1, maximum=200, required=False)

    components = [
        {"label": "DLCO % predicted", "points": None, "detail": f"{_fmt(percent)} %"},
    ]
    if z_score is not None:
        components.append({"label": "DLCO z-score", "points": None, "detail": f"{z_score:.2f}"})
    if kco is not None:
        components.append({"label": "KCO % predicted", "points": None, "detail": f"{_fmt(kco)} %"})

    if z_score is not None:
        if z_score >= -1.65:
            band, detail = "within the reference range", "The z-score is at or above the lower limit of normal (−1.65)."
        elif z_score >= -2.5:
            band, detail = "mild", "Mild reduction: z-score between −1.65 and −2.5."
        elif z_score >= -4.0:
            band, detail = "moderate", "Moderate reduction: z-score between −2.5 and −4.0."
        else:
            band, detail = "severe", "Severe reduction: z-score below −4.0."
    elif percent >= 80:
        band, detail = "no more than mild", (
            "80 % predicted or above. The ATS/ERS 2022 severity scale is defined on the "
            "z-score; confirm with the lower limit of normal of the reference equation."
        )
    elif percent >= 60:
        band, detail = "mild", "60–79 % predicted (mild reduction on the older percent-predicted scale)."
    elif percent >= 40:
        band, detail = "moderate", "40–59 % predicted (moderate reduction)."
    else:
        band, detail = "severe", "Below 40 % predicted (severe reduction)."

    return _result(
        "dlco_severity",
        score=percent,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "ATS/ERS 2022 grades severity on the z-score (−1.65 to −2.5 mild, "
            "−2.5 to −4.0 moderate, below −4.0 severe). The percent-predicted bands "
            "are the older scale and are shown only when no z-score is available.",
            "A low DLCO has many causes, including anaemia, emphysema, interstitial "
            "disease and pulmonary vascular disease; it is not a diagnosis.",
        ],
        extra={"score_unit": "% predicted"},
    )


# ---------------------------------------------------------------------------
# Function tests
# ---------------------------------------------------------------------------


def _six_mwt(inputs: Dict[str, Any]) -> Dict[str, Any]:
    distance = _num(inputs, "distance_m", minimum=0, maximum=1200)
    age = _num(inputs, "age", minimum=18, maximum=110)
    height = _num(inputs, "height_cm", minimum=80, maximum=250)
    weight = _num(inputs, "weight_kg", minimum=20, maximum=300)
    sex = _choice_value(inputs, "sex", ["female", "male"])
    pre_spo2 = _num(inputs, "pre_spo2", minimum=50, maximum=100, required=False)
    post_spo2 = _num(inputs, "post_spo2", minimum=50, maximum=100, required=False)
    borg = _num(inputs, "borg_dyspnoea", minimum=0, maximum=10, required=False)

    if sex == "male":
        predicted = 7.57 * height - 5.02 * age - 1.76 * weight - 309
    else:
        predicted = 2.11 * height - 2.29 * weight - 5.78 * age + 667
    predicted = max(predicted, 1.0)
    percent = distance / predicted * 100

    components = [
        {"label": "Distance walked", "points": None, "detail": f"{_fmt(distance)} m"},
        {"label": "Predicted distance (Enright)", "points": None, "detail": f"{predicted:.0f} m"},
        {"label": "Percent predicted", "points": None, "detail": f"{percent:.1f} %"},
    ]
    if pre_spo2 is not None and post_spo2 is not None:
        drop = pre_spo2 - post_spo2
        components.append(
            {
                "label": "SpO₂ change",
                "points": None,
                "detail": f"{pre_spo2:.0f} % → {post_spo2:.0f} % ({drop:+.0f} points)",
            }
        )
    if borg is not None:
        components.append({"label": "Borg dyspnoea", "points": None, "detail": f"{_fmt(borg)} / 10"})

    notes = [
        "The Enright reference equation estimates the distance a healthy adult of the "
        "same age, sex, height and weight would walk.",
        "A change of 30 m is the usual minimal clinically important difference.",
    ]
    if post_spo2 is not None and post_spo2 < 88:
        notes.append(
            "The saturation fell below 88 %, the usual threshold for assessing "
            "ambulatory oxygen."
        )
    band = "below predicted" if percent < 80 else "at or above 80 % of predicted"
    detail = (
        f"The patient walked {percent:.0f} % of the predicted distance. "
        + ("This is below 80 % of predicted." if percent < 80 else "This is at or above 80 % of predicted.")
    )
    return _result(
        "six_mwt",
        score=round(percent, 1),
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=notes,
        extra={"predicted_distance_m": round(predicted, 1), "score_unit": "% predicted"},
    )


#: The tolerance of a comparison of two measured volumes, in litre.
#:
#: A change that is mathematically exactly 200 mL is 0.19999999999999996
#: when it is computed from two decimals, and 0.20000000000000018 when
#: it comes the other way round. A criterion must not turn on the last
#: bit of a float.
_VOLUME_TOLERANCE = 1e-9


def _meets_bronchodilator_criterion(change_l: float, percent: float) -> bool:
    """The bronchodilator criterion of the ERS/ATS standard of 2022.

    A response is positive when the change in FEV1 or FVC is **more
    than 10 %** of the baseline **and at least 200 mL**. Both
    conditions have to hold.

    The comparison is made with a tolerance, so that a change that is
    exactly on the boundary is decided by the boundary and not by the
    representation of a float.
    """
    return change_l >= 0.2 - _VOLUME_TOLERANCE and percent > 10.0 + _VOLUME_TOLERANCE


def _bronchodilator(inputs: Dict[str, Any]) -> Dict[str, Any]:
    pre_fev1 = _num(inputs, "pre_fev1_l", minimum=0.1, maximum=10)
    post_fev1 = _num(inputs, "post_fev1_l", minimum=0.1, maximum=10)
    pre_fvc = _num(inputs, "pre_fvc_l", minimum=0.1, maximum=12, required=False)
    post_fvc = _num(inputs, "post_fvc_l", minimum=0.1, maximum=12, required=False)

    fev1_change = post_fev1 - pre_fev1
    fev1_percent = fev1_change / pre_fev1 * 100
    # The ERS/ATS technical standard of 2022 lowered the adult threshold
    # from the 12 % of the 2007 standard to 10 %, and the volume criterion
    # is still 200 mL. Both conditions have to hold.
    fev1_positive = _meets_bronchodilator_criterion(fev1_change, fev1_percent)

    components = [
        {"label": "FEV₁ before", "points": None, "detail": f"{pre_fev1:.2f} L"},
        {"label": "FEV₁ after", "points": None, "detail": f"{post_fev1:.2f} L"},
        {"label": "FEV₁ change", "points": None, "detail": f"{fev1_change:+.2f} L ({fev1_percent:+.1f} %)"},
    ]
    fvc_positive = False
    if pre_fvc is not None and post_fvc is not None:
        fvc_change = post_fvc - pre_fvc
        fvc_percent = fvc_change / pre_fvc * 100
        fvc_positive = _meets_bronchodilator_criterion(fvc_change, fvc_percent)
        components.extend(
            [
                {"label": "FVC before", "points": None, "detail": f"{pre_fvc:.2f} L"},
                {"label": "FVC after", "points": None, "detail": f"{post_fvc:.2f} L"},
                {"label": "FVC change", "points": None, "detail": f"{fvc_change:+.2f} L ({fvc_percent:+.1f} %)"},
            ]
        )

    positive = fev1_positive or fvc_positive
    band = "positive" if positive else "negative"
    if fev1_positive:
        detail = "A positive bronchodilator response: FEV₁ rose by more than 10 % and by at least 200 mL."
    elif fvc_positive:
        detail = "A positive bronchodilator response by FVC (more than 10 % and at least 200 mL), with no FEV₁ response."
    else:
        detail = "No bronchodilator response by the ERS/ATS 2022 criterion (more than 10 % and at least 200 mL in FEV₁ or FVC)."
    return _result(
        "bronchodilator_response",
        score=round(fev1_change, 2),
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The ERS/ATS criterion identifies bronchodilator responsiveness; it does not by itself diagnose or exclude asthma.",
            "The standard of 2022 uses a change of more than 10 % and at least "
            "200 mL in adults. The earlier standard of 2007 used 12 % and "
            "200 mL, so a response between 10 % and 12 % is positive under "
            "the standard this score follows and negative under the older one.",
        ],
        extra={"fev1_change_l": round(fev1_change, 2), "fev1_change_percent": round(fev1_percent, 1)},
    )


# ---------------------------------------------------------------------------
# Prognosis
# ---------------------------------------------------------------------------


def _charlson(inputs: Dict[str, Any]) -> Dict[str, Any]:
    conditions = [
        ("myocardial_infarction", "Myocardial infarction", 1),
        ("congestive_heart_failure", "Congestive heart failure", 1),
        ("peripheral_vascular_disease", "Peripheral vascular disease", 1),
        ("cerebrovascular_disease", "Cerebrovascular disease", 1),
        ("dementia", "Dementia", 1),
        ("chronic_pulmonary_disease", "Chronic pulmonary disease", 1),
        ("connective_tissue_disease", "Connective tissue disease", 1),
        ("peptic_ulcer_disease", "Peptic ulcer disease", 1),
        ("mild_liver_disease", "Mild liver disease", 1),
        ("diabetes", "Diabetes", 1),
        ("hemiplegia", "Hemiplegia", 2),
        ("moderate_severe_renal_disease", "Moderate or severe renal disease", 2),
        ("diabetes_with_complications", "Diabetes with end-organ damage", 2),
        ("any_tumour", "Any tumour", 2),
        ("leukaemia", "Leukaemia", 2),
        ("lymphoma", "Lymphoma", 2),
        ("moderate_severe_liver_disease", "Moderate or severe liver disease", 3),
        ("metastatic_solid_tumour", "Metastatic solid tumour", 6),
        ("aids", "AIDS", 6),
    ]
    components = []
    total = 0
    for input_id, label, weight in conditions:
        found = _flag(inputs, input_id)
        points = weight if found else 0
        total += points
        components.append({"label": label, "points": points})
    age = _num(inputs, "age", minimum=18, maximum=120)
    if age < 50:
        age_points = 0
    elif age < 60:
        age_points = 1
    elif age < 70:
        age_points = 2
    elif age < 80:
        age_points = 3
    else:
        age_points = 4
    total += age_points
    components.append({"label": "Age points", "points": age_points, "detail": f"{_fmt(age)} years"})

    band, detail = _band(
        total,
        [
            (0, "0", "No comorbidity points."),
            (2, "low", "1–2: low comorbidity burden."),
            (4, "moderate", "3–4: moderate comorbidity burden."),
            (None, "high", "5 or more: high comorbidity burden."),
        ],
    )
    return _result(
        "charlson",
        score=total,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The Charlson index was originally derived for one-year mortality; the "
            "age-adjusted version adds one point per decade from 50 years.",
            "Duplicate the two diabetes items only when both apply, as the original index does.",
        ],
    )


# ---------------------------------------------------------------------------
# citations and the registry
# ---------------------------------------------------------------------------

_CURB_CITATION = (
    "Lim WS, van der Eerden MM, Laing R, et al. Defining community acquired "
    "pneumonia severity on presentation to hospital: an international derivation "
    "and validation study. Thorax. 2003;58(5):377–382."
)
_BODE_CITATION = (
    "Celli BR, Cote CG, Marin JM, et al. The body-mass index, airflow obstruction, "
    "dyspnea, and exercise capacity index in chronic obstructive pulmonary disease. "
    "N Engl J Med. 2004;350(10):1005–1012."
)
_GOLD_CITATION = (
    "Global Initiative for Chronic Obstructive Lung Disease (GOLD). Global Strategy "
    "for the Diagnosis, Management, and Prevention of COPD. 2024 report."
)
_MMRC_CITATION = (
    "Bestall JC, Paul EA, Garrod R, et al. Usefulness of the Medical Research Council "
    "(MRC) dyspnoea scale as a measure of disability in patients with chronic "
    "obstructive pulmonary disease. Thorax. 1999;54(7):581–586."
)
_CAT_CITATION = (
    "Jones PW, Harding G, Berry P, et al. Development and first validation of the "
    "COPD Assessment Test. Eur Respir J. 2009;34(3):648–654."
)
_DECAF_CITATION = (
    "Steer J, Gibson J, Bourke SC. The DECAF Score: predicting hospital mortality in "
    "exacerbations of chronic obstructive pulmonary disease. Thorax. 2012;67(11):970–976."
)
_ACT_CITATION = (
    "Nathan RA, Sorkness CA, Kosinski M, et al. Development of the Asthma Control "
    "Test: a survey for assessing asthma control. J Allergy Clin Immunol. 2004;113(1):59–65."
)
_STOP_CITATION = (
    "Chung F, Abdullah HR, Liao P. STOP-Bang Questionnaire: A Practical Approach to "
    "Screen for Obstructive Sleep Apnea. Chest. 2016;149(3):631–638."
)
_ESS_CITATION = (
    "Johns MW. A new method for measuring daytime sleepiness: the Epworth sleepiness "
    "scale. Sleep. 1991;14(6):540–545."
)
_WELLS_CITATION = (
    "Wells PS, Anderson DR, Rodger M, et al. Derivation of a simple clinical model to "
    "categorize patients probability of pulmonary embolism: increasing the models "
    "utility with the SimpliRED D-dimer. Thromb Haemost. 2000;83(3):416–420."
)
_PERC_CITATION = (
    "Kline JA, Mitchell AM, Kabrhel C, et al. Clinical criteria to prevent unnecessary "
    "diagnostic testing in emergency department patients with suspected pulmonary "
    "embolism. J Thromb Haemost. 2004;2(8):1247–1255."
)
_GAP_CITATION = (
    "Ley B, Ryerson CJ, Vittinghoff E, et al. A multidimensional index and staging "
    "system for idiopathic pulmonary fibrosis. Ann Intern Med. 2012;156(10):684–691."
)
_ABG_CITATION = (
    "Rose BD, Post TW. Clinical Physiology of Acid-Base and Electrolyte Disorders. "
    "5th ed. McGraw-Hill; 2001. (Boston rules and Winter's formula.)"
)
_DLCO_CITATION = (
    "Stanojevic S, Kaminsky DA, Miller MR, et al. ERS/ATS technical standard on "
    "interpretive strategies for routine lung function tests. Eur Respir J. 2022;60(1):2101499."
)
_SIX_MWT_CITATION = (
    "Enright PL, Sherrill DL. Reference equations for the six-minute walk in healthy "
    "adults. Am J Respir Crit Care Med. 1998;158(5 Pt 1):1384–1387."
)
_BD_CITATION = (
    "Stanojevic S, Kaminsky DA, Miller MR, et al. ERS/ATS technical standard on "
    "interpretive strategies for routine lung function tests. Eur Respir J. 2022;60(1):2101499."
)
_CHARLSON_CITATION = (
    "Charlson ME, Pompei P, Ales KL, MacKenzie CR. A new method of classifying "
    "prognostic comorbidity in longitudinal studies: development and validation. "
    "J Chronic Dis. 1987;40(5):373–383."
)


def _spec(
    score_id: str,
    name: str,
    category: str,
    summary: str,
    citation: str,
    inputs: List[Dict[str, Any]],
    compute_function: Callable[[Dict[str, Any]], Dict[str, Any]],
    max_score: float,
) -> Dict[str, Any]:
    return {
        "id": score_id,
        "name": name,
        "category": category,
        "summary": summary,
        "citation": citation,
        "inputs": inputs,
        "max_score": max_score,
        "compute": compute_function,
    }


_SPEC_LIST = [
    _spec(
        "curb65",
        "CURB-65",
        "Pneumonia",
        "Five-item severity score for community-acquired pneumonia.",
        _CURB_CITATION,
        [
            _bool("confusion", "New confusion"),
            _bool("urea_gt_7", "Urea > 7 mmol/L (BUN > 19 mg/dL)"),
            _bool("rr_ge_30", "Respiratory rate ≥ 30/min"),
            _bool("hypotension", "SBP < 90 or DBP ≤ 60 mmHg"),
            _bool("age_ge_65", "Age ≥ 65 years"),
        ],
        _curb65,
        5,
    ),
    _spec(
        "crb65",
        "CRB-65",
        "Pneumonia",
        "CURB-65 without the urea result, for the office or the ward.",
        _CURB_CITATION,
        [
            _bool("confusion", "New confusion"),
            _bool("rr_ge_30", "Respiratory rate ≥ 30/min"),
            _bool("hypotension", "SBP < 90 or DBP ≤ 60 mmHg"),
            _bool("age_ge_65", "Age ≥ 65 years"),
        ],
        _crb65,
        4,
    ),
    _spec(
        "bode",
        "BODE index",
        "COPD",
        "BMI, airflow obstruction, dyspnoea and exercise capacity.",
        _BODE_CITATION,
        [
            _number("bmi", "BMI", unit="kg/m²", minimum=5, maximum=80, step=0.1),
            _number("fev1_percent_predicted", "FEV₁ % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("mmrc", "mMRC dyspnoea grade", minimum=0, maximum=4),
            _number("six_minute_walk_m", "6-minute walk distance", unit="m", minimum=0, maximum=1200),
        ],
        _bode,
        10,
    ),
    _spec(
        "gold_grade",
        "GOLD airflow limitation grade",
        "COPD",
        "GOLD 1–4 from the post-bronchodilator FEV₁.",
        _GOLD_CITATION,
        [
            _number("fev1_percent_predicted", "Post-bronchodilator FEV₁ % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("fev1_fvc_ratio_percent", "FEV₁/FVC ratio", unit="%", minimum=1, maximum=150, step=0.1, optional=True),
        ],
        _gold_grade,
        4,
    ),
    _spec(
        "gold_abe",
        "GOLD ABE group",
        "COPD",
        "The current GOLD grouping from exacerbation history and symptoms.",
        _GOLD_CITATION,
        [
            _number("moderate_exacerbations", "Moderate exacerbations in the past year", minimum=0, maximum=50),
            _bool("hospitalised_exacerbation", "At least one exacerbation with hospitalisation"),
            _number("cat", "CAT score", minimum=0, maximum=40, optional=True),
            _number("mmrc", "mMRC grade", minimum=0, maximum=4, optional=True),
        ],
        _gold_abe,
        0,
    ),
    _spec(
        "mmrc",
        "mMRC dyspnoea scale",
        "COPD",
        "The five-grade Medical Research Council dyspnoea scale.",
        _MMRC_CITATION,
        [_number("mmrc", "mMRC grade", minimum=0, maximum=4)],
        _mmrc,
        4,
    ),
    _spec(
        "cat",
        "COPD Assessment Test (CAT)",
        "COPD",
        "Eight items, each scored 0–5, for the impact of COPD on health status.",
        _CAT_CITATION,
        [
            _number(f"cat{index}", f"CAT item {index}", minimum=0, maximum=5)
            for index in range(1, 9)
        ],
        _cat,
        40,
    ),
    _spec(
        "decaf",
        "DECAF score",
        "COPD",
        "In-hospital mortality in an acute exacerbation of COPD.",
        _DECAF_CITATION,
        [
            _choice(
                "emrcd",
                "eMRCD dyspnoea",
                [
                    {"value": "1-4", "label": "eMRCD 1–4"},
                    {"value": "5a", "label": "eMRCD 5a — too breathless to leave the house, but independent when dressed"},
                    {"value": "5b", "label": "eMRCD 5b — too breathless to leave the house, and dependent when dressed"},
                ],
                default="1-4",
            ),
            _bool("eosinopenia", "Eosinopenia < 0.05 × 10⁹/L"),
            _bool("consolidation", "Consolidation on chest radiograph"),
            _bool("acidosis", "Acidosis pH < 7.30"),
            _bool("atrial_fibrillation", "Atrial fibrillation"),
        ],
        _decaf,
        6,
    ),
    _spec(
        "act",
        "Asthma Control Test (ACT)",
        "Asthma",
        "Five items, each scored 1–5, for asthma control in the past four weeks.",
        _ACT_CITATION,
        [_number(f"act{index}", f"ACT item {index}", minimum=1, maximum=5) for index in range(1, 6)],
        _act,
        25,
    ),
    _spec(
        "stop_bang",
        "STOP-BANG",
        "Sleep",
        "Eight yes/no items that screen for obstructive sleep apnoea.",
        _STOP_CITATION,
        [
            _bool("snoring", "Snoring loudly"),
            _bool("tired", "Tired or sleepy during the day"),
            _bool("observed_apnoea", "Observed apnoea or choking"),
            _bool("hypertension", "Hypertension"),
            _bool("bmi_gt_35", "BMI > 35 kg/m²"),
            _bool("age_gt_50", "Age > 50 years"),
            _bool("neck_gt_40", "Neck circumference > 40 cm"),
            _bool("male", "Male"),
        ],
        _stop_bang,
        8,
    ),
    _spec(
        "epworth",
        "Epworth Sleepiness Scale",
        "Sleep",
        "Eight situations, each scored 0–3, for daytime sleepiness.",
        _ESS_CITATION,
        [_number(f"ess{index}", f"Situation {index}", minimum=0, maximum=3) for index in range(1, 9)],
        _epworth,
        24,
    ),
    _spec(
        "wells_pe",
        "Wells score for pulmonary embolism",
        "Pulmonary embolism",
        "The seven-item pretest probability score for PE.",
        _WELLS_CITATION,
        [
            _bool("clinical_signs_dvt", "Clinical signs of DVT"),
            _bool("pe_more_likely", "PE more likely than an alternative diagnosis"),
            _bool("heart_rate_gt_100", "Heart rate > 100/min"),
            _bool("immobilisation_or_surgery", "Immobilisation ≥ 3 days or surgery within 4 weeks"),
            _bool("previous_vte", "Previous DVT or PE"),
            _bool("haemoptysis", "Haemoptysis"),
            _bool("malignancy", "Malignancy"),
        ],
        _wells_pe,
        12.5,
    ),
    _spec(
        "perc",
        "PERC rule",
        "Pulmonary embolism",
        "Eight criteria that, when all absent, exclude PE in a low-probability patient.",
        _PERC_CITATION,
        [
            _bool("age_ge_50", "Age ≥ 50 years"),
            _bool("heart_rate_ge_100", "Heart rate ≥ 100/min"),
            _bool("spo2_lt_95", "SpO₂ < 95 % on room air"),
            _bool("haemoptysis", "Haemoptysis"),
            _bool("oestrogen_use", "Oestrogen use"),
            _bool("prior_vte", "Prior DVT or PE"),
            _bool("unilateral_leg_swelling", "Unilateral leg swelling"),
            _bool("surgery_trauma_4wk", "Surgery or trauma requiring hospitalisation within 4 weeks"),
        ],
        _perc,
        8,
    ),
    _spec(
        "gap_ipf",
        "GAP index",
        "Interstitial lung disease",
        "Gender, age, FVC and DLCO staging for idiopathic pulmonary fibrosis.",
        _GAP_CITATION,
        [
            _choice(
                "sex",
                "Sex",
                [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}],
            ),
            _number("age", "Age", unit="years", minimum=18, maximum=110),
            _number("fvc_percent_predicted", "FVC % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("dlco_percent_predicted", "DLCO % predicted", unit="%", minimum=1, maximum=150, step=0.1),
        ],
        _gap_ipf,
        8,
    ),
    _spec(
        "abg",
        "Arterial blood gas",
        "Gas exchange",
        "Primary acid–base disorder, compensation and the alveolar–arterial gradient.",
        _ABG_CITATION,
        [
            _number("ph", "pH", minimum=6.5, maximum=8.0, step=0.01),
            _number("paco2_mmhg", "PaCO₂", unit="mmHg", minimum=5, maximum=150, step=0.1),
            _number("hco3_mmol_l", "HCO₃⁻", unit="mmol/L", minimum=1, maximum=60, step=0.1),
            _number("pao2_mmhg", "PaO₂", unit="mmHg", minimum=10, maximum=700, step=0.1),
            _number("fio2", "FiO₂ (0.21 or 21)", minimum=0.21, maximum=100, step=0.01, optional=True, default=0.21),
            _number("age", "Age", unit="years", minimum=0, maximum=120, optional=True),
            _number("barometric_pressure_mmhg", "Barometric pressure", unit="mmHg", minimum=400, maximum=800, optional=True, default=760),
        ],
        _abg,
        0,
    ),
    _spec(
        "dlco_severity",
        "DLCO severity",
        "Function",
        "The ATS/ERS severity band of the diffusing capacity.",
        _DLCO_CITATION,
        [
            _number("dlco_percent_predicted", "DLCO % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("dlco_z_score", "DLCO z-score", minimum=-10, maximum=5, step=0.01, optional=True),
            _number("kco_percent_predicted", "KCO % predicted", unit="%", minimum=1, maximum=200, step=0.1, optional=True),
        ],
        _dlco_severity,
        100,
    ),
    _spec(
        "six_mwt",
        "Six-minute walk test",
        "Function",
        "Distance walked against the Enright reference equation.",
        _SIX_MWT_CITATION,
        [
            _number("distance_m", "Distance walked", unit="m", minimum=0, maximum=1200),
            _number("age", "Age", unit="years", minimum=18, maximum=110),
            _number("height_cm", "Height", unit="cm", minimum=80, maximum=250, step=0.1),
            _number("weight_kg", "Weight", unit="kg", minimum=20, maximum=300, step=0.1),
            _choice(
                "sex",
                "Sex",
                [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}],
            ),
            _number("pre_spo2", "SpO₂ before", unit="%", minimum=50, maximum=100, optional=True),
            _number("post_spo2", "SpO₂ after", unit="%", minimum=50, maximum=100, optional=True),
            _number("borg_dyspnoea", "Borg dyspnoea after", minimum=0, maximum=10, step=0.5, optional=True),
        ],
        _six_mwt,
        100,
    ),
    _spec(
        "bronchodilator_response",
        "Bronchodilator response",
        "Function",
        "The ATS/ERS 12 % and 200 mL criterion for reversibility.",
        _BD_CITATION,
        [
            _number("pre_fev1_l", "FEV₁ before", unit="L", minimum=0.1, maximum=10, step=0.01),
            _number("post_fev1_l", "FEV₁ after", unit="L", minimum=0.1, maximum=10, step=0.01),
            _number("pre_fvc_l", "FVC before", unit="L", minimum=0.1, maximum=12, step=0.01, optional=True),
            _number("post_fvc_l", "FVC after", unit="L", minimum=0.1, maximum=12, step=0.01, optional=True),
        ],
        _bronchodilator,
        0,
    ),
    _spec(
        "charlson",
        "Charlson Comorbidity Index",
        "Prognosis",
        "Nineteen weighted comorbidities plus age, for the burden of comorbidity.",
        _CHARLSON_CITATION,
        [
            _bool("myocardial_infarction", "Myocardial infarction"),
            _bool("congestive_heart_failure", "Congestive heart failure"),
            _bool("peripheral_vascular_disease", "Peripheral vascular disease"),
            _bool("cerebrovascular_disease", "Cerebrovascular disease"),
            _bool("dementia", "Dementia"),
            _bool("chronic_pulmonary_disease", "Chronic pulmonary disease"),
            _bool("connective_tissue_disease", "Connective tissue disease"),
            _bool("peptic_ulcer_disease", "Peptic ulcer disease"),
            _bool("mild_liver_disease", "Mild liver disease"),
            _bool("diabetes", "Diabetes"),
            _bool("hemiplegia", "Hemiplegia"),
            _bool("moderate_severe_renal_disease", "Moderate or severe renal disease"),
            _bool("diabetes_with_complications", "Diabetes with end-organ damage"),
            _bool("any_tumour", "Any tumour"),
            _bool("leukaemia", "Leukaemia"),
            _bool("lymphoma", "Lymphoma"),
            _bool("moderate_severe_liver_disease", "Moderate or severe liver disease"),
            _bool("metastatic_solid_tumour", "Metastatic solid tumour"),
            _bool("aids", "AIDS"),
            _number("age", "Age", unit="years", minimum=18, maximum=120),
        ],
        _charlson,
        41,
    ),
]

_SPECS: Dict[str, Dict[str, Any]] = {spec["id"]: spec for spec in _SPEC_LIST}

SCORE_IDS: List[str] = [spec["id"] for spec in _SPEC_LIST]


def registry() -> List[Dict[str, Any]]:
    """Every score, with the form the app draws. No callables."""
    return [
        {key: value for key, value in spec.items() if key != "compute"}
        for spec in _SPEC_LIST
    ]


def score_spec(score_id: str) -> Dict[str, Any]:
    """One score's description, without the callable."""
    spec = _SPECS.get(score_id)
    if spec is None:
        raise KeyError(score_id)
    return {key: value for key, value in spec.items() if key != "compute"}


def compute(score_id: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Compute one score from its inputs.

    Raises ``KeyError`` for an unknown score and ``ValueError`` for an
    input that is missing, out of range or of the wrong type. The API
    turns both into a 4xx answer; nothing is silently defaulted.
    """
    spec = _SPECS.get(score_id)
    if spec is None:
        raise KeyError(score_id)
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an object")
    return spec["compute"](inputs)
