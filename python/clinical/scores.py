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

from .evidence import INSTRUMENT_RIGHTS
from .toolkit import TOOLS as _TOOLS
from .units import check_units, normalise_inputs

__all__ = ["CATEGORIES", "SCORE_IDS", "compute", "registry", "score_spec"]


CATEGORIES = [
    "Pneumonia",
    "Sepsis",
    "COPD",
    "Asthma",
    "Sleep",
    "Pulmonary embolism",
    "Interstitial lung disease",
    "Pleural",
    "Ventilation",
    "Bronchiectasis",
    "Pulmonary hypertension",
    "Lung cancer",
    "Gas exchange",
    "Function",
    "Prognosis",
    "Smoking",
    "Renal function",
    "Imaging",
    "Point-of-care ultrasound",
    "Infection",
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


def _bool(
    input_id: str,
    label: str,
    *,
    help_text: str = "",
    optional: bool = False,
) -> Dict[str, Any]:
    return _input(
        input_id,
        label,
        "bool",
        help_text=help_text,
        optional=optional,
    )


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


def _optional_flag(inputs: Dict[str, Any], input_id: str) -> Optional[bool]:
    """A flag that may be absent.

    ``_flag`` with ``required=False`` answers ``False`` for a value that
    was never given, and a question that was never asked is not a
    question whose answer is "no".  This helper keeps the three apart,
    so that an instrument can report an unmeasured item as absent.
    """
    value = inputs.get(input_id)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _flag(inputs, input_id)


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

    grade = gold_grade(fev1, ratio)

    return _result(
        "gold_grade",
        score=fev1,
        band=grade["band"],
        detail=grade["detail"],
        components=[
            {"label": "FEV₁ % predicted", "points": None, "detail": f"{_fmt(fev1)} %"},
            *(
                [{"label": "FEV₁/FVC", "points": None, "detail": f"{_fmt(ratio)} %"}]
                if ratio is not None
                else []
            ),
        ],
        inputs=inputs,
        notes=grade["notes"],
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
    paco2 = _num(inputs, "paco2_mmhg", minimum=10, maximum=150)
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


def _bronchodilator(inputs: Dict[str, Any]) -> Dict[str, Any]:
    pre_fev1 = _num(inputs, "pre_fev1_l", minimum=0.1, maximum=10)
    post_fev1 = _num(inputs, "post_fev1_l", minimum=0.1, maximum=10)
    fev1_predicted = _num(inputs, "fev1_predicted_l", minimum=0.1, maximum=10)
    pre_fvc = _num(inputs, "pre_fvc_l", minimum=0.1, maximum=12, required=False)
    post_fvc = _num(inputs, "post_fvc_l", minimum=0.1, maximum=12, required=False)
    fvc_predicted = _num(inputs, "fvc_predicted_l", minimum=0.1, maximum=12, required=False)

    result = bronchodilator_response(
        pre_fev1_l=pre_fev1,
        post_fev1_l=post_fev1,
        fev1_predicted_l=fev1_predicted,
        pre_fvc_l=pre_fvc,
        post_fvc_l=post_fvc,
        fvc_predicted_l=fvc_predicted,
    )

    components = []
    for item in result["components"]:
        components.append(
            {
                "label": item["label"],
                "points": None,
                "detail": item["detail"],
            }
        )

    fev1_change = post_fev1 - pre_fev1
    fev1_percent = fev1_change * 100.0 / fev1_predicted
    return _result(
        "bronchodilator_response",
        score=round(fev1_change, 2),
        band=result["band"],
        detail=(
            "A positive bronchodilator response: the change is more than "
            "10 % of the predicted value in the FEV1 or in the FVC."
            if result["criterion_met"]
            else "No bronchodilator response by the criterion of the ERS/ATS "
                 "standard of 2022: the change is not more than 10 % of the "
                 "predicted value in the FEV1 or in the FVC."
        ),
        components=components,
        inputs=inputs,
        notes=result["notes"] + [
            "The ERS/ATS criterion identifies bronchodilator responsiveness; "
            "it does not by itself diagnose or exclude asthma.",
        ],
        extra={
            "fev1_change_l": round(fev1_change, 2),
            "fev1_change_percent_of_predicted": round(fev1_percent, 1),
        },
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
# Pneumonia severity, sepsis and pleural fluid
# ---------------------------------------------------------------------------


def _psi(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The Pneumonia Severity Index of Fine et al.

    The index has two steps. A patient of 50 years or younger with no
    comorbidity, no abnormal vital sign and no hypoxia is class I and is
    **not assigned points**; the point total starts at step two. A class
    that is not a number is returned as a class, never as a zero.
    """
    age = _num(inputs, "age", minimum=18, maximum=120)
    sex = _choice_value(inputs, "sex", ["female", "male"])
    nursing_home = _flag(inputs, "nursing_home")
    neoplastic = _flag(inputs, "neoplastic_disease")
    liver = _flag(inputs, "liver_disease")
    chf = _flag(inputs, "congestive_heart_failure")
    cva = _flag(inputs, "cerebrovascular_disease")
    renal = _flag(inputs, "renal_disease")
    altered = _flag(inputs, "altered_mental_status")
    rr = _num(inputs, "respiratory_rate", minimum=0, maximum=80)
    sbp = _num(inputs, "systolic_bp", minimum=20, maximum=300)
    temp = _num(inputs, "temperature_c", minimum=25, maximum=45)
    hr = _num(inputs, "heart_rate", minimum=20, maximum=300)
    ph = _num(inputs, "ph", minimum=6.5, maximum=8.0, required=False)
    bun = _num(inputs, "bun_mg_dl", minimum=0, maximum=200, required=False)
    sodium = _num(inputs, "sodium_mmol_l", minimum=90, maximum=200, required=False)
    glucose = _num(inputs, "glucose_mg_dl", minimum=0, maximum=1500, required=False)
    haematocrit = _num(inputs, "hematocrit_percent", minimum=10, maximum=70, required=False)
    pao2 = _num(inputs, "pao2_mmhg", minimum=10, maximum=700, required=False)
    spo2 = _num(inputs, "spo2_percent", minimum=50, maximum=100, required=False)
    effusion = _flag(inputs, "pleural_effusion")

    abnormal_vital = (
        altered
        or rr >= 30
        or sbp < 90
        or temp < 35
        or temp >= 40
        or hr >= 125
    )
    hypoxia = (pao2 is not None and pao2 < 60) or (
        spo2 is not None and spo2 < 90
    )
    comorbidity = neoplastic or liver or chf or cva or renal
    oxygenation_missing = pao2 is None and spo2 is None

    if age <= 50 and not comorbidity and not abnormal_vital and not hypoxia:
        if oxygenation_missing:
            return _result(
                "psi",
                score=None,
                band="Indeterminate",
                detail=(
                    "The patient would be class I if oxygenation were normal, but "
                    "neither PaO₂ nor SpO₂ was entered. Class I cannot be confirmed "
                    "without an oxygenation assessment."
                ),
                components=[
                    {
                        "label": "Step 1 screen",
                        "points": None,
                        "detail": "Oxygenation was not measured.",
                    }
                ],
                inputs=inputs,
                notes=[
                    "Class I requires a PaO₂ of 60 mmHg or more, or an SpO₂ of 90 % or "
                    "more; without either value the class is not assigned.",
                    "A class that was not confirmed is shown as indeterminate, not as "
                    "the lowest-risk class.",
                ],
                extra={"score_display": "Indeterminate", "score_unit": "class"},
            )
        return _result(
            "psi",
            score=None,
            band="Class I",
            detail=(
                "Class I: age 50 years or younger, no listed comorbidity, no abnormal "
                "vital sign and no hypoxia. The derivation cohort mortality was 0.1 %."
            ),
            components=[
                {
                    "label": "Step 1 screen",
                    "points": None,
                    "detail": "No risk factor that moves the patient to step 2.",
                }
            ],
            inputs=inputs,
            notes=[
                "Class I is a triage category, not a point total; no score is assigned.",
                "The index was derived for community-acquired pneumonia and supports "
                "the site of care. It is not an order to admit or discharge.",
            ],
            extra={"score_display": "Class I", "score_unit": "class"},
        )

    age_points = age if sex == "male" else age - 10
    items = [
        ("Age (female: age − 10)", age_points, f"{_fmt(age)} years, {sex}"),
        ("Nursing home resident", 10 if nursing_home else 0, "yes" if nursing_home else "no"),
        ("Neoplastic disease", 30 if neoplastic else 0, "yes" if neoplastic else "no"),
        ("Liver disease", 20 if liver else 0, "yes" if liver else "no"),
        ("Congestive heart failure", 10 if chf else 0, "yes" if chf else "no"),
        ("Cerebrovascular disease", 10 if cva else 0, "yes" if cva else "no"),
        ("Renal disease", 10 if renal else 0, "yes" if renal else "no"),
        ("Altered mental status", 20 if altered else 0, "yes" if altered else "no"),
        ("Respiratory rate ≥ 30/min", 20 if rr >= 30 else 0, f"{_fmt(rr)} /min"),
        ("Systolic BP < 90 mmHg", 20 if sbp < 90 else 0, f"{_fmt(sbp)} mmHg"),
        ("Temperature < 35 or ≥ 40 °C", 15 if (temp < 35 or temp >= 40) else 0, f"{_fmt(temp)} °C"),
        ("Heart rate ≥ 125/min", 10 if hr >= 125 else 0, f"{_fmt(hr)} /min"),
        ("pH < 7.35", 30 if ph is not None and ph < 7.35 else 0, "not measured" if ph is None else f"{ph:.2f}"),
        ("BUN ≥ 30 mg/dL", 20 if bun is not None and bun >= 30 else 0, "not measured" if bun is None else f"{_fmt(bun)} mg/dL"),
        ("Sodium < 130 mmol/L", 20 if sodium is not None and sodium < 130 else 0, "not measured" if sodium is None else f"{_fmt(sodium)} mmol/L"),
        ("Glucose ≥ 250 mg/dL", 10 if glucose is not None and glucose >= 250 else 0, "not measured" if glucose is None else f"{_fmt(glucose)} mg/dL"),
        ("Haematocrit < 30 %", 10 if haematocrit is not None and haematocrit < 30 else 0, "not measured" if haematocrit is None else f"{_fmt(haematocrit)} %"),
        ("PaO₂ < 60 mmHg or SpO₂ < 90 %", 10 if hypoxia else 0, "yes" if hypoxia else "no"),
        ("Pleural effusion", 10 if effusion else 0, "yes" if effusion else "no"),
    ]
    components = [
        {"label": label, "points": _fmt(points), "detail": detail}
        for label, points, detail in items
    ]
    score = sum(points for _, points, _ in items)
    missing = []
    if ph is None:
        missing.append("arterial pH")
    if bun is None:
        missing.append("blood urea nitrogen")
    if sodium is None:
        missing.append("sodium")
    if glucose is None:
        missing.append("glucose")
    if haematocrit is None:
        missing.append("haematocrit")
    if pao2 is None and spo2 is None:
        missing.append("PaO₂ or SpO₂")
    if score <= 70:
        cls, mortality = "II", "0.6 %"
        detail = f"Class II (≤ 70 points). Mortality in the derivation cohort was {mortality}."
    elif score <= 90:
        cls, mortality = "III", "2.8 %"
        detail = f"Class III (71–90 points). Mortality in the derivation cohort was {mortality}."
    elif score <= 130:
        cls, mortality = "IV", "8.2 %"
        detail = f"Class IV (91–130 points). Mortality in the derivation cohort was {mortality}."
    else:
        cls, mortality = "V", "29.2 %"
        detail = f"Class V (> 130 points). Mortality in the derivation cohort was {mortality}."

    if missing:
        detail = (
            f"{detail} These variables were not measured: {', '.join(missing)}. "
            "The point total is therefore a lower bound and the class may be underestimated."
        )
    extra = {
        "score_display": f"Class {cls} ({_fmt(score)} points)",
        "score_unit": "points",
    }
    if missing:
        extra["missing_inputs"] = missing
    return _result(
        "psi",
        score=score,
        band=f"Class {cls}",
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "A laboratory value that was not measured adds no point, so the point total "
            "is a lower bound; the missing values are listed and the class may be "
            "underestimated.",
            "The class describes the risk of the derivation cohort. It does not replace "
            "the clinician's judgement about the site of care.",
        ],
        extra=extra,
    )


def _qsofa(inputs: Dict[str, Any]) -> Dict[str, Any]:
    components = [
        {"label": "Respiratory rate ≥ 22/min", "points": 1 if _flag(inputs, "rr_ge_22") else 0},
        {"label": "Altered mentation (GCS < 15)", "points": 1 if _flag(inputs, "altered_mentation") else 0},
        {"label": "Systolic BP ≤ 100 mmHg", "points": 1 if _flag(inputs, "sbp_le_100") else 0},
    ]
    score = sum(item["points"] for item in components)
    if score >= 2:
        band = "high risk"
        detail = (
            "Two or three criteria are present. In a patient with a suspected "
            "infection, this identifies a higher risk of a poor outcome and prompts "
            "assessment for organ dysfunction."
        )
    else:
        band = "not high risk"
        detail = "Fewer than two criteria are present; qSOFA does not identify a higher risk."
    return _result(
        "qsofa",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "qSOFA is a bedside prompt, not the definition of sepsis. Sepsis is "
            "defined as a suspected infection with organ dysfunction, and the SOFA "
            "score is the measure of that dysfunction.",
            "A qSOFA below 2 does not exclude sepsis.",
        ],
    )


def _spesi(inputs: Dict[str, Any]) -> Dict[str, Any]:
    components = [
        {"label": "Age > 80 years", "points": 1 if _flag(inputs, "age_gt_80") else 0},
        {"label": "History of cancer", "points": 1 if _flag(inputs, "cancer") else 0},
        {"label": "Chronic cardiopulmonary disease", "points": 1 if _flag(inputs, "chronic_cardiopulmonary") else 0},
        {"label": "Heart rate ≥ 110/min", "points": 1 if _flag(inputs, "heart_rate_ge_110") else 0},
        {"label": "Systolic BP < 100 mmHg", "points": 1 if _flag(inputs, "sbp_lt_100") else 0},
        {"label": "SpO₂ < 90 %", "points": 1 if _flag(inputs, "spo2_lt_90") else 0},
    ]
    score = sum(item["points"] for item in components)
    if score == 0:
        band = "low risk"
        detail = (
            "No criterion is present. The 30-day mortality of this group in the "
            "derivation cohort was about 1.0 %."
        )
    else:
        band = "high risk"
        detail = (
            f"{score} criterion/criteria present. The 30-day mortality of this group "
            "in the derivation cohort was about 10.9 %."
        )
    return _result(
        "spesi",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The simplified PESI is a prognostic rule for confirmed pulmonary "
            "embolism; it is not a diagnostic score.",
            "The mortality figures are cohort estimates, not a prediction for this patient.",
        ],
    )


def _geneva_revised(inputs: Dict[str, Any]) -> Dict[str, Any]:
    heart_rate = _num(inputs, "heart_rate", minimum=20, maximum=300)
    if heart_rate < 75:
        hr_points = 0
        hr_detail = f"{_fmt(heart_rate)} /min (< 75)"
    elif heart_rate < 95:
        hr_points = 3
        hr_detail = f"{_fmt(heart_rate)} /min (75–94)"
    else:
        hr_points = 5
        hr_detail = f"{_fmt(heart_rate)} /min (≥ 95)"
    components = [
        {"label": "Age > 65 years", "points": 1 if _flag(inputs, "age_gt_65") else 0},
        {"label": "Previous DVT or PE", "points": 3 if _flag(inputs, "previous_vte") else 0},
        {"label": "Surgery or fracture within 1 month", "points": 2 if _flag(inputs, "surgery_or_fracture_1mo") else 0},
        {"label": "Active malignancy", "points": 2 if _flag(inputs, "active_malignancy") else 0},
        {"label": "Unilateral lower limb pain", "points": 3 if _flag(inputs, "unilateral_leg_pain") else 0},
        {"label": "Haemoptysis", "points": 2 if _flag(inputs, "haemoptysis") else 0},
        {"label": "Heart rate", "points": hr_points, "detail": hr_detail},
        {"label": "Pain on deep palpation and unilateral oedema", "points": 4 if _flag(inputs, "leg_palpation_edema") else 0},
    ]
    score = sum(item["points"] for item in components)
    band, detail = _band(
        score,
        [
            (3, "low", "0–3: low probability of pulmonary embolism."),
            (10, "intermediate", "4–10: intermediate probability."),
            (None, "high", "11–22: high probability."),
        ],
    )
    return _result(
        "geneva_revised",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "This is the revised Geneva score of 2006, not the original Geneva score.",
            "The score estimates pretest probability; it is not a diagnosis and it "
            "does not replace the diagnostic algorithm of the clinician.",
        ],
    )


def _lights_criteria(inputs: Dict[str, Any]) -> Dict[str, Any]:
    pleural_protein = _num(inputs, "pleural_protein_g_dl", minimum=0.1, maximum=12)
    serum_protein = _num(inputs, "serum_protein_g_dl", minimum=0.1, maximum=15)
    pleural_ldh = _num(inputs, "pleural_ldh_iu_l", minimum=1, maximum=5000)
    serum_ldh = _num(inputs, "serum_ldh_iu_l", minimum=1, maximum=5000)
    ldh_uln = _num(inputs, "serum_ldh_upper_limit_iu_l", minimum=1, maximum=5000, required=False)

    protein_ratio = pleural_protein / serum_protein
    ldh_ratio = pleural_ldh / serum_ldh
    protein_positive = protein_ratio > 0.5
    ldh_ratio_positive = ldh_ratio > 0.6
    ldh_absolute_positive = None if ldh_uln is None else pleural_ldh > (2.0 / 3.0) * ldh_uln

    components = [
        {
            "label": "Pleural / serum protein > 0.5",
            "points": 1 if protein_positive else 0,
            "detail": f"{protein_ratio:.2f}",
        },
        {
            "label": "Pleural / serum LDH > 0.6",
            "points": 1 if ldh_ratio_positive else 0,
            "detail": f"{ldh_ratio:.2f}",
        },
        {
            "label": "Pleural LDH > 2/3 of the serum upper limit",
            "points": None if ldh_absolute_positive is None else (1 if ldh_absolute_positive else 0),
            "detail": (
                "not assessable: the serum LDH upper limit was not entered"
                if ldh_absolute_positive is None
                else (
                    f"{_fmt(pleural_ldh)} IU/L vs {_fmt((2.0 / 3.0) * ldh_uln)} IU/L"
                )
            ),
        },
    ]

    if protein_positive or ldh_ratio_positive or ldh_absolute_positive is True:
        band = "exudate"
        detail = (
            "At least one of Light's criteria is met, so the fluid is classified as an "
            "exudate."
        )
    elif ldh_absolute_positive is None:
        band = "indeterminate"
        detail = (
            "Neither the protein nor the LDH ratio is positive, but the third criterion "
            "cannot be checked without the serum LDH upper limit. The fluid cannot be "
            "called a transudate on this data."
        )
    else:
        band = "transudate"
        detail = "None of Light's three criteria is met, so the fluid is classified as a transudate."

    return _result(
        "lights_criteria",
        score=None,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "Light's criteria classify an effusion as an exudate when any one of the "
            "three criteria is met.",
            "The criteria misclassify some transudates as exudates, especially in "
            "patients on diuretics or with heart failure. The serum-to-pleural protein "
            "gradient and the clinical context remain part of the assessment.",
            "A criterion that cannot be checked is shown as not assessable; it is never "
            "counted as negative.",
        ],
        extra={"score_display": band.capitalize(), "score_unit": "class"},
    )


# ---------------------------------------------------------------------------
# Ventilation and oxygenation
# ---------------------------------------------------------------------------


def _rsbi(inputs: Dict[str, Any]) -> Dict[str, Any]:
    respiratory_rate = _num(inputs, "respiratory_rate", minimum=1, maximum=80)
    tidal_volume_ml = _num(inputs, "tidal_volume_ml", minimum=50, maximum=2000)
    rsbi = respiratory_rate / (tidal_volume_ml / 1000.0)
    if rsbi < 105:
        band = "favourable"
        detail = (
            "Below 105 breaths/min/L, the threshold below which the derivation cohort "
            "was more likely to wean successfully."
        )
    else:
        band = "unfavourable"
        detail = (
            "At or above 105 breaths/min/L, the threshold above which the derivation "
            "cohort was more likely to fail a weaning trial."
        )
    components = [
        {"label": "Respiratory rate", "points": None, "detail": f"{_fmt(respiratory_rate)} /min"},
        {"label": "Tidal volume", "points": None, "detail": f"{_fmt(tidal_volume_ml)} mL"},
        {"label": "Rapid shallow breathing index", "points": None, "detail": f"{rsbi:.1f} breaths/min/L"},
    ]
    return _result(
        "rsbi",
        score=round(rsbi, 1),
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The index is measured during a spontaneous breathing trial, with the "
            "patient breathing through a T-piece or with low pressure support.",
            "The threshold of 105 was derived in a single-centre cohort; it supports, "
            "but does not replace, the clinical assessment of readiness to extubate.",
        ],
        extra={"score_display": f"{rsbi:.0f} breaths/min/L", "score_unit": "breaths/min/L"},
    )


def _rox_index(inputs: Dict[str, Any]) -> Dict[str, Any]:
    spo2 = _num(inputs, "spo2_percent", minimum=50, maximum=100)
    fio2 = _num(inputs, "fio2", minimum=0.21, maximum=100)
    respiratory_rate = _num(inputs, "respiratory_rate", minimum=1, maximum=80)
    fio2_fraction = fio2 / 100.0 if fio2 > 1 else fio2
    if fio2_fraction < 0.21:
        raise ValueError("fio2 must be at least 0.21 or 21 %")
    result = rox_index(spo2, fio2_fraction, respiratory_rate)
    components = [
        {"label": "SpO₂", "points": None, "detail": f"{_fmt(spo2)} %"},
        {"label": "FiO₂", "points": None, "detail": f"{fio2_fraction * 100:.0f} %"},
        {"label": "Respiratory rate", "points": None, "detail": f"{_fmt(respiratory_rate)} /min"},
        {"label": "ROX index", "points": None, "detail": f"{result['index']:.2f}"},
    ]
    return _result(
        "rox_index",
        score=result["index"],
        band=result["band"],
        detail=result["detail"],
        components=components,
        inputs={**inputs, "fio2": fio2_fraction},
        notes=result["notes"],
        extra={"score_display": f"{result['index']:.2f}", "score_unit": "index"},
    )


def _ards_berlin(inputs: Dict[str, Any]) -> Dict[str, Any]:
    pao2 = _num(inputs, "pao2_mmhg", minimum=10, maximum=700)
    fio2 = _num(inputs, "fio2", minimum=0.21, maximum=100)
    peep = _num(inputs, "peep_cmh2o", minimum=0, maximum=40)
    bilateral = _flag(inputs, "bilateral_infiltrates")
    alternative = _flag(inputs, "alternative_explanation")
    within_one_week = _flag(inputs, "within_one_week")
    fio2_fraction = fio2 / 100.0 if fio2 > 1 else fio2
    if fio2_fraction < 0.21:
        raise ValueError("fio2 must be at least 0.21 or 21 %")
    pf_ratio = pao2 / fio2_fraction

    result = berlin_ards(
        within_one_week=within_one_week,
        not_cardiac_failure_or_fluid_overload=not alternative,
        bilateral_opacities=bilateral,
        pao2_fio2_mmhg=pf_ratio,
        peep_cm_h2o=peep,
    )

    components = [
        {"label": "PaO₂", "points": None, "detail": f"{_fmt(pao2)} mmHg"},
        {"label": "FiO₂", "points": None, "detail": f"{fio2_fraction * 100:.0f} %"},
        {"label": "PEEP", "points": None, "detail": f"{_fmt(peep)} cmH₂O"},
        {"label": "PaO₂/FiO₂", "points": None, "detail": f"{pf_ratio:.0f} mmHg"},
    ]
    components.extend(
        {
            "label": item["label"],
            "points": 1 if item["met"] else 0,
        }
        for item in result["criteria"]
    )

    return _result(
        "ards_berlin",
        score=round(pf_ratio, 0),
        band=result["band"],
        detail=result["detail"],
        components=components,
        inputs={**inputs, "fio2": fio2_fraction},
        notes=result["notes"],
        extra={
            "score_display": f"{pf_ratio:.0f} mmHg",
            "score_unit": "mmHg",
            "severity": result["severity"],
            "meets_definition": result["meets_definition"],
        },
    )


# ---------------------------------------------------------------------------
# COPD, interstitial disease and bronchiectasis
# ---------------------------------------------------------------------------


def _dose_index(inputs: Dict[str, Any]) -> Dict[str, Any]:
    mmrc = _int(inputs, "mmrc", minimum=0, maximum=4)
    fev1 = _num(inputs, "fev1_percent_predicted", minimum=1, maximum=150)
    current_smoker = _flag(inputs, "current_smoker")
    exacerbations = _int(inputs, "exacerbations_past_year", minimum=0, maximum=50)

    if mmrc <= 1:
        dyspnoea_points = 0
    elif mmrc == 2:
        dyspnoea_points = 1
    elif mmrc == 3:
        dyspnoea_points = 2
    else:
        dyspnoea_points = 3
    if fev1 >= 50:
        obstruction_points = 0
    elif fev1 >= 30:
        obstruction_points = 1
    else:
        obstruction_points = 2
    smoking_points = 1 if current_smoker else 0
    exacerbation_points = 1 if exacerbations >= 2 else 0

    components = [
        {"label": "Dyspnoea (mMRC)", "points": dyspnoea_points, "detail": f"grade {mmrc}"},
        {"label": "Airflow obstruction", "points": obstruction_points, "detail": f"FEV₁ {_fmt(fev1)} % predicted"},
        {"label": "Current smoker", "points": smoking_points, "detail": "yes" if current_smoker else "no"},
        {"label": "Exacerbations in the past year", "points": exacerbation_points, "detail": f"{exacerbations}"},
    ]
    score = sum(item["points"] for item in components)
    if score >= 4:
        band = "high risk"
        detail = (
            "A DOSE index of 4 or more, the threshold associated with an increased "
            "risk of exacerbation and death in the derivation and validation cohorts."
        )
    else:
        band = "lower risk"
        detail = "A DOSE index below 4."
    return _result(
        "dose_index",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The DOSE index was derived in COPD; it combines dyspnoea, obstruction, "
            "smoking and exacerbation history.",
            "It does not replace the exacerbation history or the clinical assessment.",
        ],
    )


def _cpi(inputs: Dict[str, Any]) -> Dict[str, Any]:
    dlco = _num(inputs, "dlco_percent_predicted", minimum=1, maximum=150)
    fvc = _num(inputs, "fvc_percent_predicted", minimum=1, maximum=150)
    fev1 = _num(inputs, "fev1_percent_predicted", minimum=1, maximum=150)
    cpi = 91.0 - 0.65 * dlco - 0.53 * fvc + 0.34 * fev1
    components = [
        {"label": "DLCO % predicted", "points": None, "detail": f"{_fmt(dlco)} %"},
        {"label": "FVC % predicted", "points": None, "detail": f"{_fmt(fvc)} %"},
        {"label": "FEV₁ % predicted", "points": None, "detail": f"{_fmt(fev1)} %"},
        {"label": "Composite physiologic index", "points": None, "detail": f"{cpi:.1f}"},
    ]
    return _result(
        "cpi",
        score=round(cpi, 1),
        band="index",
        detail=(
            "A continuous index of physiologic impairment. Higher values indicate worse "
            "physiology; the index has no published severity cut-off."
        ),
        components=components,
        inputs=inputs,
        notes=[
            "The CPI was derived in idiopathic pulmonary fibrosis and correlates with "
            "the extent of disease on CT.",
            "It is a continuous index, not a stage and not a prediction of survival for "
            "this patient.",
        ],
        extra={"score_display": f"{cpi:.1f}", "score_unit": "index"},
    )


def _faced(inputs: Dict[str, Any]) -> Dict[str, Any]:
    fev1 = _num(inputs, "fev1_percent_predicted", minimum=1, maximum=150)
    age = _num(inputs, "age", minimum=18, maximum=110)
    pseudomonas = _flag(inputs, "pseudomonas_colonization")
    lobes = _int(inputs, "lobes_involved", minimum=1, maximum=6)
    mmrc = _int(inputs, "mmrc", minimum=0, maximum=4)

    if fev1 >= 50:
        fev1_points = 0
    elif fev1 >= 30:
        fev1_points = 1
    else:
        fev1_points = 2
    age_points = 1 if age >= 70 else 0
    pseudomonas_points = 1 if pseudomonas else 0
    extension_points = 1 if lobes >= 3 else 0
    dyspnoea_points = 1 if mmrc >= 3 else 0

    components = [
        {"label": "FEV₁", "points": fev1_points, "detail": f"{_fmt(fev1)} % predicted"},
        {"label": "Age", "points": age_points, "detail": f"{_fmt(age)} years"},
        {"label": "Pseudomonas colonisation", "points": pseudomonas_points, "detail": "yes" if pseudomonas else "no"},
        {"label": "Lobes involved", "points": extension_points, "detail": f"{lobes}"},
        {"label": "Dyspnoea (mMRC)", "points": dyspnoea_points, "detail": f"grade {mmrc}"},
    ]
    score = sum(item["points"] for item in components)
    if score <= 2:
        band, mortality = "mild", "4 %"
        detail = f"Mild FACED (0–2). Five-year mortality in the derivation cohort was {mortality}."
    elif score <= 4:
        band, mortality = "moderate", "25 %"
        detail = f"Moderate FACED (3–4). Five-year mortality in the derivation cohort was {mortality}."
    else:
        band, mortality = "severe", "56 %"
        detail = f"Severe FACED (5–7). Five-year mortality in the derivation cohort was {mortality}."
    return _result(
        "faced",
        score=score,
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "FACED was derived in non-cystic fibrosis bronchiectasis and predicts "
            "mortality and exacerbation risk.",
            "The mortality figures are cohort estimates, not a prediction for this patient.",
        ],
    )


# ---------------------------------------------------------------------------
# Sleep, asthma and lung function interpretation
# ---------------------------------------------------------------------------


def _osa_severity(inputs: Dict[str, Any]) -> Dict[str, Any]:
    ahi = _num(inputs, "ahi", minimum=0, maximum=200)
    if ahi < 5:
        band = "no obstructive sleep apnoea"
        detail = "An apnoea–hypopnoea index below 5 events per hour."
    elif ahi < 15:
        band = "mild"
        detail = "Mild obstructive sleep apnoea: 5 to fewer than 15 events per hour."
    elif ahi < 30:
        band = "moderate"
        detail = "Moderate obstructive sleep apnoea: 15 to fewer than 30 events per hour."
    else:
        band = "severe"
        detail = "Severe obstructive sleep apnoea: 30 or more events per hour."
    components = [
        {"label": "Apnoea–hypopnoea index", "points": None, "detail": f"{ahi:.1f} events/h"},
    ]
    return _result(
        "osa_severity",
        score=round(ahi, 1),
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "The severity bands are the ones of the American Academy of Sleep Medicine.",
            "The diagnosis of obstructive sleep apnoea also requires symptoms or a "
            "comorbidity; the index alone is not the diagnosis.",
        ],
        extra={"score_display": f"{ahi:.1f} events/h", "score_unit": "events/h"},
    )


def _feno(inputs: Dict[str, Any]) -> Dict[str, Any]:
    feno = _num(inputs, "feno_ppb", minimum=0, maximum=300)
    if feno < 25:
        band = "low"
        detail = (
            "Below 25 ppb. In an adult, a low value argues against eosinophilic "
            "airway inflammation."
        )
    elif feno <= 50:
        band = "intermediate"
        detail = "25–50 ppb. The value does not clearly separate the two states."
    else:
        band = "high"
        detail = (
            "Above 50 ppb. In an adult, a high value supports eosinophilic airway "
            "inflammation and a response to corticosteroids."
        )
    components = [{"label": "FeNO", "points": None, "detail": f"{feno:.0f} ppb"}]
    return _result(
        "feno",
        score=round(feno, 1),
        band=band,
        detail=detail,
        components=components,
        inputs=inputs,
        notes=[
            "These are the adult thresholds of the ATS clinical practice guideline; "
            "the thresholds for children are lower.",
            "Smoking and inhaled or oral corticosteroids lower FeNO. The value supports "
            "the assessment; it does not diagnose asthma by itself.",
        ],
        extra={"score_display": f"{feno:.0f} ppb", "score_unit": "ppb"},
    )


def _spirometry_pattern(inputs: Dict[str, Any]) -> Dict[str, Any]:
    ratio_z = _num(inputs, "fev1_fvc_z", minimum=-10, maximum=10)
    fvc_z = _num(inputs, "fvc_z", minimum=-10, maximum=10)
    fev1_z = _num(inputs, "fev1_z", minimum=-10, maximum=10)

    obstruction = ratio_z < -1.645
    low_fvc = fvc_z < -1.645
    if obstruction and low_fvc:
        pattern = "Mixed pattern"
        pattern_detail = (
            "The FEV₁/FVC ratio and the FVC are both below the lower limit of normal. "
            "A low FVC with obstruction can be pseudorestriction from air trapping; "
            "confirm restriction with lung volumes."
        )
    elif obstruction:
        pattern = "Obstructive pattern"
        pattern_detail = "The FEV₁/FVC ratio is below the lower limit of normal."
    elif low_fvc:
        pattern = "Restrictive pattern"
        pattern_detail = (
            "The FVC is below the lower limit of normal with a preserved FEV₁/FVC "
            "ratio. Confirm restriction with lung volumes."
        )
    else:
        pattern = "Normal spirometry"
        pattern_detail = (
            "The FEV₁/FVC ratio and the FVC are at or above the lower limit of normal."
        )

    if fev1_z >= -1.645:
        severity = "no reduction"
    elif fev1_z >= -2.5:
        severity = "mild reduction"
    elif fev1_z >= -4.0:
        severity = "moderate reduction"
    else:
        severity = "severe reduction"

    components = [
        {"label": "FEV₁/FVC z-score", "points": None, "detail": f"{ratio_z:.2f}"},
        {"label": "FVC z-score", "points": None, "detail": f"{fvc_z:.2f}"},
        {"label": "FEV₁ z-score", "points": None, "detail": f"{fev1_z:.2f}"},
        {"label": "Pattern", "points": None, "detail": pattern},
        {"label": "Severity", "points": None, "detail": f"{severity} in FEV₁"},
    ]
    return _result(
        "spirometry_pattern",
        score=None,
        band=pattern,
        detail=f"{pattern}: {pattern_detail} FEV₁ shows {severity}.",
        components=components,
        inputs=inputs,
        notes=[
            "The lower limit of normal is a z-score of −1.645 (the fifth percentile) "
            "in the ERS/ATS 2022 interpretive strategy.",
            "The severity scale is the one of the same standard: mild −1.65 to −2.5, "
            "moderate −2.5 to −4.0 and severe below −4.0.",
            "A restrictive pattern on spirometry is a suggestion; total lung capacity "
            "is needed to confirm restriction.",
        ],
        extra={"score_display": pattern, "score_unit": "pattern"},
    )


# ---------------------------------------------------------------------------
# Performance status and cancer stage
# ---------------------------------------------------------------------------


def _ecog(inputs: Dict[str, Any]) -> Dict[str, Any]:
    grade = _int(inputs, "ecog", minimum=0, maximum=5)
    descriptions = {
        0: "Fully active, able to carry on all pre-disease performance without restriction.",
        1: "Restricted in physically strenuous activity but ambulatory and able to carry out light work.",
        2: "Ambulatory and capable of all self-care but unable to carry out any work; up and about more than 50 % of waking hours.",
        3: "Capable of only limited self-care; confined to bed or chair more than 50 % of waking hours.",
        4: "Completely disabled; cannot carry out any self-care; totally confined to bed or chair.",
        5: "Dead.",
    }
    return _result(
        "ecog",
        score=grade,
        band=f"ECOG {grade}",
        detail=descriptions[grade],
        components=[{"label": "ECOG performance status", "points": grade, "detail": descriptions[grade]}],
        inputs=inputs,
        notes=[
            "Performance status is assigned by the clinician from the patient's "
            "function; it is not computed from the other values.",
            "The grade is used in oncology and in the assessment for lung "
            "transplantation; it is not a treatment decision by itself.",
        ],
        extra={"score_display": f"ECOG {grade}", "score_unit": "grade"},
    )


def _who_fc(inputs: Dict[str, Any]) -> Dict[str, Any]:
    functional_class = _int(inputs, "who_fc", minimum=1, maximum=4)
    descriptions = {
        1: "No limitation of physical activity; ordinary physical activity does not cause undue dyspnoea or fatigue.",
        2: "Slight limitation of physical activity; comfortable at rest, but ordinary activity causes dyspnoea or fatigue.",
        3: "Marked limitation of physical activity; comfortable at rest, but less than ordinary activity causes dyspnoea or fatigue.",
        4: "Unable to carry out any physical activity without symptoms; dyspnoea or fatigue may be present at rest.",
    }
    roman = {1: "I", 2: "II", 3: "III", 4: "IV"}[functional_class]
    return _result(
        "who_fc",
        score=functional_class,
        band=f"Class {roman}",
        detail=descriptions[functional_class],
        components=[{"label": "WHO functional class", "points": functional_class, "detail": descriptions[functional_class]}],
        inputs=inputs,
        notes=[
            "The WHO functional class is a clinical judgement about breathlessness "
            "and activity in pulmonary hypertension.",
            "It is not derived from haemodynamics and it is not a treatment decision.",
        ],
        extra={"score_display": f"WHO FC {roman}", "score_unit": "class"},
    )


def _tnm_lung(inputs: Dict[str, Any]) -> Dict[str, Any]:
    t = _choice_value(inputs, "t_stage", ["tis", "t1a", "t1b", "t1c", "t2a", "t2b", "t3", "t4"])
    n = _choice_value(inputs, "n_stage", ["n0", "n1", "n2", "n3"])
    m = _choice_value(inputs, "m_stage", ["m0", "m1a", "m1b", "m1c"])

    if t == "tis" and (n != "n0" or m != "m0"):
        raise ValueError("carcinoma in situ is only staged as Tis N0 M0")

    if m in ("m1a", "m1b"):
        stage = "IVA"
    elif m == "m1c":
        stage = "IVB"
    elif t == "tis":
        stage = "0"
    elif n == "n0":
        stage = {
            "t1a": "IA1",
            "t1b": "IA2",
            "t1c": "IA3",
            "t2a": "IB",
            "t2b": "IIA",
            "t3": "IIB",
            "t4": "IIIA",
        }[t]
    elif n == "n1":
        if t in ("t1a", "t1b", "t1c", "t2a", "t2b"):
            stage = "IIB"
        elif t in ("t3", "t4"):
            stage = "IIIA"
        else:
            stage = "IIIB"
    elif n == "n2":
        if t in ("t1a", "t1b", "t1c", "t2a", "t2b"):
            stage = "IIIA"
        elif t in ("t3", "t4"):
            stage = "IIIB"
        else:
            stage = "IIIC"
    else:
        if t in ("t1a", "t1b", "t1c", "t2a", "t2b"):
            stage = "IIIB"
        else:
            stage = "IIIC"

    labels = {
        "tis": "Tis",
        "t1a": "T1a",
        "t1b": "T1b",
        "t1c": "T1c",
        "t2a": "T2a",
        "t2b": "T2b",
        "t3": "T3",
        "t4": "T4",
        "n0": "N0",
        "n1": "N1",
        "n2": "N2",
        "n3": "N3",
        "m0": "M0",
        "m1a": "M1a",
        "m1b": "M1b",
        "m1c": "M1c",
    }
    components = [
        {"label": "Primary tumour", "points": None, "detail": labels[t]},
        {"label": "Regional nodes", "points": None, "detail": labels[n]},
        {"label": "Distant metastasis", "points": None, "detail": labels[m]},
    ]
    return _result(
        "tnm_lung",
        score=None,
        band=f"Stage {stage}",
        detail=(
            f"Stage {stage} of the IASLC eighth edition for {labels[t]} {labels[n]} "
            f"{labels[m]} non-small cell lung cancer."
        ),
        components=components,
        inputs=inputs,
        notes=[
            "The stage grouping is the eighth edition of the IASLC/UICC TNM "
            "classification for non-small cell lung cancer.",
            "The group does not distinguish clinical from pathologic stage, and it "
            "does not apply to small cell lung cancer or mesothelioma.",
            "The T, N and M descriptors are assigned from imaging, biopsy and "
            "surgical findings by the clinical team.",
        ],
        extra={"score_display": f"Stage {stage}", "score_unit": "stage"},
    )


# ---------------------------------------------------------------------------
# The rules of the intensive care, of the imaging follow-up and of the
# asthma biologics
#
# The arithmetic lives in ``clinical.critical_care`` and in
# ``clinical.guidelines``, where the source and the limits of each rule
# are written down next to it.  What follows is the adapter that turns
# the result of a rule into the shape the app draws.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The reference values of the lung function tests
# ---------------------------------------------------------------------------


def _reference_components(
    values: Dict[str, Any],
    measured_keys: Tuple[str, ...] = (),
) -> List[Dict[str, Any]]:
    """The rows the app draws for a set of reference values."""
    rows: List[Dict[str, Any]] = []
    for name, entry in values.items():
        detail = f"predicted {_fmt(entry['predicted'])} {entry['unit']}"
        if name in measured_keys and entry.get("measured") is not None:
            detail = (
                f"{_fmt(entry['measured'])} {entry['unit']}, "
                f"{_fmt(entry['percent_predicted'])} % of the predicted "
                f"{_fmt(entry['predicted'])} {entry['unit']} "
                f"(z {_fmt(entry['z_score'])})"
            )
        rows.append(
            {
                "label": name.replace("_", " "),
                "points": None,
                "detail": detail,
            }
        )
    return rows


def _dlco_gli2017(inputs: Dict[str, Any]) -> Dict[str, Any]:
    age = _num(inputs, "age_years", minimum=5, maximum=90)
    height = _num(inputs, "height_cm", minimum=100, maximum=220)
    sex = _choice_value(inputs, "sex", {"male", "female"})
    dlco = _num(inputs, "dlco_measured", minimum=0.1, maximum=40, required=False)
    haemoglobin = _num(inputs, "haemoglobin_g_dl", minimum=3, maximum=20, required=False)

    result = dlco_reference(
        age,
        sex,
        height,
        dlco_measured=dlco,
        haemoglobin_g_dl=haemoglobin,
    )
    values = result["values"]
    components = _reference_components(values, ("DLCO",))
    if result["haemoglobin_adjusted"] is not None:
        adjusted = result["haemoglobin_adjusted"]
        components.append(
            {
                "label": "DLCO, adjusted for the haemoglobin",
                "points": None,
                "detail": (
                    f"predicted {_fmt(adjusted['predicted'])} mL/min/mmHg "
                    f"(x{_fmt(adjusted['factor'])})"
                ),
            }
        )

    score = None
    band = "reference values"
    if dlco is not None:
        score = values["DLCO"]["percent_predicted"]
        if values["DLCO"]["below_lower_limit_of_normal"]:
            band = "below the lower limit of normal"
        elif values["DLCO"]["above_upper_limit_of_normal"]:
            band = "above the upper limit of normal"
        else:
            band = "within the limits of normal"

    return _result(
        "dlco_gli2017",
        score=score,
        band=band,
        detail=(
            f"The predicted DLCO is {_fmt(values['DLCO']['predicted'])} mL/min/mmHg "
            f"and the predicted KCO is {_fmt(values['KCO_trad']['predicted'])} "
            f"mL/min/mmHg/L. The lower limit of normal of the DLCO is "
            f"{_fmt(values['DLCO']['lower_limit_of_normal'])} mL/min/mmHg."
        ),
        components=components,
        inputs=inputs,
        notes=result["notes"] + [
            f"The measurement standard is {_ATS_ERS_DLCO_CITATION}",
        ],
        extra={
            "equations": result["equations"],
            "values": values,
            "haemoglobin_adjusted": result["haemoglobin_adjusted"],
        },
    )


def _lung_volumes_gli2021(inputs: Dict[str, Any]) -> Dict[str, Any]:
    age = _num(inputs, "age_years", minimum=5, maximum=80)
    height = _num(inputs, "height_cm", minimum=100, maximum=220)
    sex = _choice_value(inputs, "sex", {"male", "female"})

    result = lung_volume_reference(age, sex, height)
    values = result["values"]
    return _result(
        "lung_volumes_gli2021",
        score=None,
        band="reference values",
        detail=(
            f"The predicted total lung capacity is {_fmt(values['TLC']['predicted'])} L, "
            f"the residual volume {_fmt(values['RV']['predicted'])} L and the ratio "
            f"of the residual volume to the total lung capacity "
            f"{_fmt(values['RV_TLC']['predicted'])} %."
        ),
        components=_reference_components(values),
        inputs=inputs,
        notes=result["notes"],
        extra={"equations": result["equations"], "values": values},
    )


def _spirometry_gli_global(inputs: Dict[str, Any]) -> Dict[str, Any]:
    age = _num(inputs, "age_years", minimum=3, maximum=95)
    height = _num(inputs, "height_cm", minimum=90, maximum=230)
    sex = _choice_value(inputs, "sex", {"male", "female"})

    result = race_neutral_spirometry(age, sex, height)
    values = result["values"]
    return _result(
        "spirometry_gli_global",
        score=None,
        band="reference values",
        detail=(
            f"The race-neutral predicted FEV1 is {_fmt(values['FEV1']['predicted'])} L, "
            f"the predicted FVC {_fmt(values['FVC']['predicted'])} L and the predicted "
            f"ratio {_fmt(values['FEV1FVC']['predicted'])}."
        ),
        components=_reference_components(values),
        inputs=inputs,
        notes=result["notes"],
        extra={"equations": result["equations"], "values": values},
    )


def _flow_reference_hankinson(inputs: Dict[str, Any]) -> Dict[str, Any]:
    age = _num(inputs, "age_years", minimum=8, maximum=80)
    height = _num(inputs, "height_cm", minimum=100, maximum=220)
    sex = _choice_value(inputs, "sex", {"male", "female"})
    ethnicity = _choice_value(
        inputs,
        "ethnicity",
        {"caucasian", "african_american", "mexican_american"},
    )
    peak_flow = _num(inputs, "peak_flow_l_s", minimum=0.5, maximum=20, required=False)
    fef = _num(inputs, "fef25_75_l_s", minimum=0.1, maximum=15, required=False)

    measured: Dict[str, float] = {}
    if peak_flow is not None:
        measured["PEF"] = peak_flow
    if fef is not None:
        measured["FEF25_75"] = fef

    result = flow_reference(age, sex, height, ethnicity=ethnicity, measured=measured)
    values = result["values"]
    score = None
    band = "reference values"
    if peak_flow is not None:
        score = values["PEF"]["percent_predicted"]
        if values["PEF"]["below_lower_limit_of_normal"]:
            band = "peak flow below the lower limit of normal"
        elif values["PEF"]["above_upper_limit_of_normal"]:
            band = "peak flow above the upper limit of normal"
        else:
            band = "peak flow within the limits of normal"

    return _result(
        "flow_reference_hankinson",
        score=score,
        band=band,
        detail=(
            f"The predicted peak flow is {_fmt(values['PEF']['predicted'])} L/s and the "
            f"predicted FEF25-75 {_fmt(values['FEF25_75']['predicted'])} L/s."
        ),
        components=_reference_components(values, ("PEF", "FEF25_75")),
        inputs=inputs,
        notes=result["notes"],
        extra={"equations": result["equations"], "values": values},
    )


def _pbw_ardsnet(inputs: Dict[str, Any]) -> Dict[str, Any]:
    height = _num(inputs, "height_cm", minimum=100, maximum=220)
    sex = _choice_value(inputs, "sex", {"male", "female"})
    pbw = predicted_body_weight(height, sex)
    return _result(
        "pbw_ardsnet",
        score=round(pbw, 1),
        band="predicted body weight",
        detail=(
            f"The predicted body weight is {pbw:.1f} kg. It is the weight that "
            f"the normal lung volume of a person of that height and sex is "
            f"expected to have, and it is what the tidal volume of the "
            f"ARDSNet trial was set from. It is not the weight of the patient."
        ),
        components=[
            {
                "label": "Predicted body weight",
                "value": f"{pbw:.1f} kg",
                "points": None,
            },
            {
                "label": "Height",
                "value": f"{height:g} cm",
                "points": None,
            },
            {"label": "Sex", "value": sex, "points": None},
        ],
        inputs=inputs,
        notes=[
            "Men: 50 + 0.91 x (height in cm - 152.4). Women: 45.5 + 0.91 x "
            "(height in cm - 152.4).",
            "The formula is the one published in the protocol of the ARDSNet "
            "trial. It is the Devine formula, and the 1974 paper that first "
            "published it in inches was a case study on gentamicin dosing.",
        ],
    )


def _ardsnet_low_vt(inputs: Dict[str, Any]) -> Dict[str, Any]:
    pbw = _num(inputs, "pbw_kg", minimum=30, maximum=120)
    plateau = _num(inputs, "plateau_pressure_cm_h2o", minimum=5, maximum=60)
    dyspnoea = _flag(inputs, "severe_dyspnoea", required=False)
    result = ardsnet_tidal_volume(pbw, plateau, dyspnoea=dyspnoea)
    return _result(
        "ardsnet_low_vt",
        score=result["target_ml"],
        band=result["verdict"],
        detail=result["detail"],
        components=[
            {
                "label": "Target tidal volume (6 mL/kg PBW)",
                "value": f"{result['target_ml']:g} mL",
                "points": None,
            },
            {
                "label": "Range of the protocol",
                "value": f"{result['minimum_ml']:g} to {result['maximum_ml']:g} mL",
                "points": None,
            },
            {
                "label": "Plateau pressure limit",
                "value": "30 cm H2O",
                "points": None,
            },
        ],
        inputs=inputs,
        notes=[
            "The protocol starts at 8 mL/kg of predicted body weight and "
            "reduces by 1 mL/kg at intervals of no longer than two hours to "
            "6 mL/kg, with a plateau pressure of 30 cm H2O or less. A tidal "
            "volume below 4 mL/kg is not used.",
            "The trial report does not contain a single sentence that says "
            "\"6 mL/kg, range 4 to 8\". The summary is a summary.",
        ],
        extra={
            "target_ml": result["target_ml"],
            "minimum_ml": result["minimum_ml"],
            "maximum_ml": result["maximum_ml"],
            "dyspnoea_maximum_ml": result["dyspnoea_maximum_ml"],
        },
    )


def _driving_pressure(inputs: Dict[str, Any]) -> Dict[str, Any]:
    tidal_volume = _num(inputs, "tidal_volume_ml", minimum=50, maximum=1500)
    plateau = _num(inputs, "plateau_pressure_cm_h2o", minimum=5, maximum=60)
    peep = _num(inputs, "peep_cm_h2o", minimum=0, maximum=30)
    result = driving_pressure(tidal_volume, plateau, peep)
    return _result(
        "driving_pressure",
        score=result["driving_pressure_cm_h2o"],
        band="driving pressure",
        detail=(
            f"The driving pressure is {result['driving_pressure_cm_h2o']:g} "
            f"cm H2O and the compliance of the respiratory system is "
            f"{result['compliance_ml_cm_h2o']:g} mL per cm H2O. The driving "
            f"pressure is a derived value: the tidal volume divided by the "
            f"compliance."
        ),
        components=[
            {
                "label": "Driving pressure",
                "value": f"{result['driving_pressure_cm_h2o']:g} cm H2O",
                "points": None,
            },
            {
                "label": "Compliance of the respiratory system",
                "value": f"{result['compliance_ml_cm_h2o']:g} mL/cm H2O",
                "points": None,
            },
            {
                "label": "Plateau pressure minus PEEP",
                "value": f"{result['plateau_minus_peep_cm_h2o']:g} cm H2O",
                "points": None,
            },
        ],
        inputs=inputs,
        notes=result["notes"],
    )


def _static_compliance(inputs: Dict[str, Any]) -> Dict[str, Any]:
    tidal_volume = _num(inputs, "tidal_volume_ml", minimum=50, maximum=1500)
    plateau = _num(inputs, "plateau_pressure_cm_h2o", minimum=5, maximum=60)
    peep = _num(inputs, "peep_cm_h2o", minimum=0, maximum=30)
    total = _flag(inputs, "total_peep_measured", required=False)
    result = static_compliance(
        tidal_volume, plateau, peep, total_peep=total
    )
    return _result(
        "static_compliance",
        score=result["compliance_ml_cm_h2o"],
        band="compliance of the respiratory system",
        detail=(
            f"The compliance is {result['compliance_ml_cm_h2o']:g} mL per cm "
            f"H2O, using the {result['peep_kind']} PEEP."
        ),
        components=[
            {
                "label": "Compliance",
                "value": f"{result['compliance_ml_cm_h2o']:g} mL/cm H2O",
                "points": None,
            },
            {
                "label": "PEEP used",
                "value": f"{result['peep_used_cm_h2o']:g} cm H2O ({result['peep_kind']})",
                "points": None,
            },
        ],
        inputs=inputs,
        notes=result["notes"],
    )


def _ltot_bts(inputs: Dict[str, Any]) -> Dict[str, Any]:
    pao2 = _num(inputs, "pao2_kpa", minimum=3, maximum=20)
    haematocrit = _num(
        inputs, "haematocrit_percent", minimum=10, maximum=70, required=False
    )
    result = ltot_eligibility(
        pao2,
        peripheral_oedema=_flag(inputs, "peripheral_oedema"),
        polycythaemia=_flag(inputs, "polycythaemia"),
        pulmonary_hypertension=_flag(inputs, "pulmonary_hypertension"),
        haematocrit_percent=haematocrit,
        stable_copd=_flag(inputs, "stable_copd"),
    )
    components = [
        {"label": item["label"], "points": 1 if item["met"] else 0}
        for item in result["criteria"]
    ]
    return _result(
        "ltot_bts",
        score=None if result["eligible"] is None else (1 if result["eligible"] else 0),
        band=(
            "not assessable"
            if result["eligible"] is None
            else ("criteria met" if result["eligible"] else "criteria not met")
        ),
        detail=result["detail"],
        components=components,
        inputs=inputs,
        notes=result["notes"],
        extra={"eligible": result["eligible"]},
    )


def _rapid_pleural(inputs: Dict[str, Any]) -> Dict[str, Any]:
    bun = _num(inputs, "bun_mg_dl", minimum=1, maximum=200, required=False)
    age = _num(inputs, "age_years", minimum=1, maximum=120, required=False)
    result = rapid_score(
        bun_mg_dl=bun,
        age_years=age,
        purulence=_flag(inputs, "purulence"),
        chest_source=_flag(inputs, "chest_source"),
        not_eating=_flag(inputs, "not_eating"),
    )
    return _result(
        "rapid_pleural",
        score=result["score"],
        band=result["band"],
        detail=result["detail"],
        components=result["components"],
        inputs=inputs,
        notes=result["notes"],
        extra={"known_score": result["known_score"]},
    )


def _fleischner_nodule(inputs: Dict[str, Any]) -> Dict[str, Any]:
    age = _num(inputs, "age_years", minimum=18, maximum=120)
    size = _num(inputs, "nodule_size_mm", minimum=1, maximum=100)
    nodule_type = _choice_value(
        inputs,
        "nodule_type",
        {"solid", "multiple_solid", "ground_glass", "part_solid"},
    )
    result = fleischner_surveillance(
        age_years=age,
        nodule_type=nodule_type,
        nodule_size_mm=size,
        risk_factors=_flag(inputs, "risk_factors"),
    )
    return _result(
        "fleischner_nodule",
        score=None,
        band=result["recommendation"],
        detail=result["detail"],
        components=[
            {"label": "Nodule type", "value": nodule_type, "points": None},
            {"label": "Size", "value": f"{size:g} mm", "points": None},
            {
                "label": "Risk",
                "value": result.get("risk", "not applicable"),
                "points": None,
            },
        ],
        inputs=inputs,
        notes=result["notes"],
        extra={
            "applicable": result["applicable"],
            "recommendation": result["recommendation"],
        },
    )


def _ppf_progression(inputs: Dict[str, Any]) -> Dict[str, Any]:
    def optional(name, low, high):
        return _num(inputs, name, minimum=low, maximum=high, required=False)

    result = ppf_progression(
        fvc_measured_ml=optional("fvc_measured_ml", 100, 10000),
        fvc_predicted_ml=optional("fvc_predicted_ml", 100, 10000),
        fvc_previous_measured_ml=optional("fvc_previous_measured_ml", 100, 10000),
        fvc_previous_predicted_ml=optional("fvc_previous_predicted_ml", 100, 10000),
        dlco_measured=optional("dlco_measured", 0.1, 40),
        dlco_predicted=optional("dlco_predicted", 0.1, 40),
        dlco_previous_measured=optional("dlco_previous_measured", 0.1, 40),
        dlco_previous_predicted=optional("dlco_previous_predicted", 0.1, 40),
        ct_extent_percent=optional("ct_extent_percent", 0, 100),
        previous_ct_extent_percent=optional("previous_ct_extent_percent", 0, 100),
        months_between=optional("months_between", 1, 60) or 12,
    )
    components = [
        {
            "label": item["domain"],
            "value": (
                "absent"
                if item["met"] is None
                else ("progression" if item["met"] else "no progression")
            ),
            "points": None,
        }
        for item in result["domains"]
    ]
    band = {
        True: "criteria met",
        False: "criteria not met",
        None: "not assessable",
    }[result["criteria_met"]]
    return _result(
        "ppf_progression",
        score=None if result["criteria_met"] is None else result["met_domains"],
        band=band,
        detail=result["detail"],
        components=components,
        inputs=inputs,
        notes=result["notes"],
        extra={"criteria_met": result["criteria_met"]},
    )


def _asthma_biologic(inputs: Dict[str, Any]) -> Dict[str, Any]:
    eos = _num(inputs, "eosinophils_per_ul", minimum=0, maximum=5000, required=False)
    feno = _num(inputs, "feno_ppb", minimum=0, maximum=300, required=False)
    ige = _num(inputs, "total_ige_iu_ml", minimum=1, maximum=5000, required=False)
    perennial = inputs.get("perennial_allergen")
    perennial = None if perennial is None else bool(perennial)
    result = asthma_biologic_response(
        eosinophils_per_ul=eos,
        feno_ppb=feno,
        total_ige_iu_ml=ige,
        perennial_allergen=perennial,
    )
    components = [
        {
            "label": item["biologic"],
            "value": (
                "absent"
                if item["threshold_met"] is None
                else ("threshold met" if item["threshold_met"] else "threshold not met")
            ),
            "points": None,
        }
        for item in result["candidates"]
    ]
    return _result(
        "asthma_biologic",
        score=None if result["band"] == "not assessable" else len(result["met"]),
        band=result["band"],
        detail=result["detail"],
        components=components,
        inputs=inputs,
        notes=result["notes"],
        extra={"candidates": result["candidates"]},
    )


# ---------------------------------------------------------------------------
# citations and the registry
# ---------------------------------------------------------------------------

from clinical.critical_care import (  # noqa: E402
    ARDSNET_VT_CITATION as _ARDSNET_VT_CITATION,
    BERLIN_CITATION as _BERLIN_CITATION,
    BTS_LTOT_CITATION as _BTS_LTOT_CITATION,
    COMPLIANCE_CITATION as _COMPLIANCE_CITATION,
    DRIVING_PRESSURE_CITATION as _DRIVING_PRESSURE_CITATION,
    PBW_CITATION as _PBW_CITATION,
    RAPID_CITATION as _RAPID_CITATION,
    ROX_CITATION as _ROX_CITATION,
    ardsnet_tidal_volume,
    berlin_ards,
    driving_pressure,
    ltot_eligibility,
    predicted_body_weight,
    rapid_score,
    rox_index,
    static_compliance,
)
from clinical.guidelines import (  # noqa: E402
    ASTHMA_BIOLOGIC_CITATION as _ASTHMA_BIOLOGIC_CITATION,
    FLEISCHNER_CITATION as _FLEISCHNER_CITATION,
    PPF_CITATION as _PPF_CITATION,
    asthma_biologic_response,
    fleischner_surveillance,
    ppf_progression,
)
from clinical.pft_references import (  # noqa: E402
    ATS_ERS_DLCO_CITATION as _ATS_ERS_DLCO_CITATION,
    BDR_CITATION as _BDR_CITATION,
    GLI_2017_CITATION as _GLI_2017_CITATION,
    GLI_2021_CITATION as _GLI_2021_CITATION,
    GLI_GLOBAL_2022_CITATION as _GLI_GLOBAL_2022_CITATION,
    GOLD_2025_CITATION as _GOLD_2025_CITATION,
    HANKINSON_1999_CITATION as _HANKINSON_1999_CITATION,
    bronchodilator_response,
    dlco_reference,
    flow_reference,
    gold_grade,
    lung_volume_reference,
    race_neutral_spirometry,
)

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
_GOLD_CITATION = _GOLD_2025_CITATION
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
_CHARLSON_CITATION = (
    "Charlson ME, Pompei P, Ales KL, MacKenzie CR. A new method of classifying "
    "prognostic comorbidity in longitudinal studies: development and validation. "
    "J Chronic Dis. 1987;40(5):373–383."
)
_PSI_CITATION = (
    "Fine MJ, Auble TE, Yealy DM, et al. A prediction rule to identify low-risk "
    "patients with community-acquired pneumonia. N Engl J Med. 1997;336(4):243–250."
)
_QSOFA_CITATION = (
    "Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus "
    "Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA. 2016;315(8):801–810."
)
_SPESI_CITATION = (
    "Jiménez D, Aujesky D, Moores L, et al. Simplification of the pulmonary embolism "
    "severity index for prognostication in patients with acute symptomatic pulmonary "
    "embolism. Arch Intern Med. 2010;170(15):1383–1389."
)
_GENEVA_CITATION = (
    "Le Gal G, Righini M, Roy PM, et al. Prediction of pulmonary embolism in the "
    "emergency department: the revised Geneva score. Ann Intern Med. 2006;144(3):165–171."
)
_LIGHT_CITATION = (
    "Light RW, Macgregor MI, Luchsinger PC, Ball WC Jr. Pleural effusions: the "
    "diagnostic separation of transudates and exudates. Ann Intern Med. "
    "1972;77(4):507–513."
)
_RSBI_CITATION = (
    "Yang KL, Tobin MJ. A prospective study of indexes predicting the outcome of "
    "trials of weaning from mechanical ventilation. N Engl J Med. 1991;324(21):1445–1450."
)
_ROX_CITATION = (
    "Roca O, Caralt B, Messika J, et al. An index combining respiratory rate and "
    "oxygenation to predict outcome of nasal high-flow therapy. Am J Respir Crit Care "
    "Med. 2019;199(11):1368–1376."
)
_ARDS_CITATION = (
    "ARDS Definition Task Force; Ranieri VM, Rubenfeld GD, Thompson BT, et al. Acute "
    "respiratory distress syndrome: the Berlin Definition. JAMA. 2012;307(23):2526–2533."
)
_DOSE_CITATION = (
    "Jones RC, Donaldson GC, Chavannes NH, et al. Derivation and validation of a "
    "composite index of severity in patients with COPD. Thorax. 2009;64(8):678–683."
)
_CPI_CITATION = (
    "Wells AU, Desai SR, Rubens MB, et al. Idiopathic pulmonary fibrosis: a composite "
    "physiologic index derived from disease extent observed by computed tomography. "
    "Am J Respir Crit Care Med. 2003;167(7):962–969."
)
_FACED_CITATION = (
    "Martinez-Garcia MA, de Gracia J, Vendrell Relat M, et al. Multidimensional approach "
    "to non-cystic fibrosis bronchiectasis: the FACED score. Eur Respir J. "
    "2014;43(5):1357–1365."
)
_AHI_CITATION = (
    "Kapur VK, Auckley DH, Chowdhuri S, et al. Clinical practice guideline for "
    "diagnostic testing for adult obstructive sleep apnea: an American Academy of Sleep "
    "Medicine clinical practice guideline. J Clin Sleep Med. 2017;13(3):479–504."
)
_FENO_CITATION = (
    "Dweik RA, Boggs PB, Erzurum SC, et al. An official ATS clinical practice "
    "guideline: interpretation of exhaled nitric oxide levels (FENO) for clinical "
    "applications. Am J Respir Crit Care Med. 2011;184(5):602–615."
)
_SPIRO_PATTERN_CITATION = (
    "Stanojevic S, Kaminsky DA, Miller MR, et al. ERS/ATS technical standard on "
    "interpretive strategies for routine lung function tests. Eur Respir J. "
    "2022;60(1):2101499."
)
_ECOG_CITATION = (
    "Oken MM, Creech RH, Tormey DC, et al. Toxicity and response criteria of the "
    "Eastern Cooperative Oncology Group. Am J Clin Oncol. 1982;5(6):649–655."
)
_WHO_FC_CITATION = (
    "Rich S, ed. Primary pulmonary hypertension: executive summary from the World "
    "Symposium on Primary Pulmonary Hypertension 1998. World Health Organization; 1998."
)
_TNM_CITATION = (
    "Goldstraw P, Chansky K, Crowley J, et al. The IASLC Lung Cancer Staging Project: "
    "proposals for revision of the TNM stage groupings in the forthcoming (eighth) "
    "edition of the TNM classification for lung cancer. J Thorac Oncol. "
    "2016;11(1):39–51."
)
_ACID_BASE_CITATION = (
    "Bates D. A Guide to Blood Gas Analysis and Interpretation. 2nd ed. Philadelphia: "
    "Lippincott Williams & Wilkins; 2011. (Winter's formula, the anion gap and the "
    "delta ratio.) Rose BD, Post TW. Clinical Physiology of Acid-Base and Electrolyte "
    "Disorders. 5th ed. McGraw-Hill; 2001."
)
_FAGERSTROM_CITATION = (
    "Fagerström KO, Brismare T. The Fagerström Test for Nicotine Dependence: a "
    "revision of the original test. J Behav Ther Exp Psychiatry. 1981;12(2):121–125."
)
_COCKCROFT_CITATION = (
    "Cockcroft DW, Gault MH. Calculation of creatinine clearance without measuring "
    "urine. Nephron. 1976;16(3):231–241."
)
_CKD_EPI_CITATION = (
    "Inker LA, Endfoldt C, Tattersall J, et al. New Creatinine- and Cystatin C-Based "
    "Equations to Estimate GFR without Race. N Engl J Med. 2021;385(19):1737–1749."
)
_VDT_CITATION = (
    "MacMahon H, Baldwin DR, Tammemägi MC, et al. Nodules for the Radiologist: The "
    "2017 Fleischner Society Statement. Radiology. 2017;284(1):228–243."
)
_CARDIAC_RATIO_CITATION = (
    "Monreal L, Konstantinides S, Torbica A, et al. 2019 ESC Guidelines for the "
    "management of acute pulmonary embolism. Eur Heart J. 2019;40(22):1930–1947. "
    "(The RV/LV diameter ratio of 1.0.) Hansmann TW, et al. Pulmonary artery diameter "
    "to aorta diameter ratio: a CT indicator of pulmonary hypertension? Eur Radiol. "
    "2013;23(9):2351–2358."
)
_LUS_CITATION = (
    "Volpicelli C, Mussa A, Garofalo G, et al. Bedside lung ultrasound in the "
    "assessment of alveolar-interstitial syndrome. Am J Emerg Med. 2006;24(5):689–696. "
    "(The eight-zone B-line protocol and its score.)"
)
_MDR_CITATION = (
    "Magiorakos G, Srinivasan A, Landry H, et al. Multidrug-resistant, extensively "
    "drug-resistant and pandrug-resistant bacteria: an international expert proposal "
    "for the standardisation of terminology and definitions. Clin Microbiol Infect. "
    "2012;18(3):265–274."
)
_CPAP_CITATION = (
    "Patil SP, Ayappa IA, Caples SM, Kimoff RJ, Patel SR, Harrod CG. Optimizing "
    "sleep therapy: overview of the PAP adherence issue. J Clin Sleep Med. "
    "2013;9(8):809–816. (The four-hour and seventy-per-cent criterion.)"
)


def _tool(score_id: str) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """The compute function of a tool from :mod:`clinical.toolkit`."""

    def compute(inputs: Dict[str, Any]) -> Dict[str, Any]:
        payload = _TOOLS[score_id](inputs)
        return _result(
            score_id,
            score=payload.get("score"),
            band=payload["band"],
            detail=payload["detail"],
            components=payload["components"],
            inputs=inputs,
            notes=payload.get("notes"),
            extra=payload.get("extra"),
        )

    return compute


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
            _number("mmrc", "mMRC dyspnoea grade", unit="grade 0-4", minimum=0, maximum=4),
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
            _number("moderate_exacerbations", "Moderate exacerbations in the past year", unit="exacerbations/year", minimum=0, maximum=50),
            _bool("hospitalised_exacerbation", "At least one exacerbation with hospitalisation"),
            _number("cat", "CAT score", unit="points (0-40)", minimum=0, maximum=40, optional=True),
            _number("mmrc", "mMRC grade", unit="grade 0-4", minimum=0, maximum=4, optional=True),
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
        [_number("mmrc", "mMRC grade", unit="grade 0-4", minimum=0, maximum=4)],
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
            _number(
                f"cat{index}",
                f"CAT item {index}",
                unit="points (0-5)",
                minimum=0,
                maximum=5,
            )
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
        [
            _number(
                f"act{index}",
                f"ACT item {index}",
                unit="points (1-5)",
                minimum=1,
                maximum=5,
            )
            for index in range(1, 6)
        ],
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
        [
            _number(
                f"ess{index}",
                f"Situation {index}",
                unit="points (0-3)",
                minimum=0,
                maximum=3,
            )
            for index in range(1, 9)
        ],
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
            _number("ph", "pH", unit="pH", minimum=6.5, maximum=8.0, step=0.01),
            _number("paco2_mmhg", "PaCO₂", unit="mmHg", minimum=10, maximum=150, step=0.1),
            _number("hco3_mmol_l", "HCO₃⁻", unit="mmol/L", minimum=1, maximum=60, step=0.1),
            _number("pao2_mmhg", "PaO₂", unit="mmHg", minimum=10, maximum=700, step=0.1),
            _number("fio2", "FiO₂ (0.21 or 21)", unit="% or fraction", minimum=0.21, maximum=100, step=0.01, optional=True, default=0.21),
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
            _number("dlco_z_score", "DLCO z-score", unit="z-score", minimum=-10, maximum=5, step=0.01, optional=True),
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
            _number("borg_dyspnoea", "Borg dyspnoea after", unit="grade 0-10", minimum=0, maximum=10, step=0.5, optional=True),
        ],
        _six_mwt,
        100,
    ),
    _spec(
        "bronchodilator_response",
        "Bronchodilator response",
        "Function",
        "The ERS/ATS 2022 criterion: more than 10 % of the predicted value in the FEV₁ or the FVC.",
        _BDR_CITATION,
        [
            _number("pre_fev1_l", "FEV₁ before", unit="L", minimum=0.1, maximum=10, step=0.01),
            _number("post_fev1_l", "FEV₁ after", unit="L", minimum=0.1, maximum=10, step=0.01),
            _number("fev1_predicted_l", "FEV₁ predicted", unit="L", minimum=0.1, maximum=10, step=0.01),
            _number("pre_fvc_l", "FVC before", unit="L", minimum=0.1, maximum=12, step=0.01, optional=True),
            _number("post_fvc_l", "FVC after", unit="L", minimum=0.1, maximum=12, step=0.01, optional=True),
            _number("fvc_predicted_l", "FVC predicted", unit="L", minimum=0.1, maximum=12, step=0.01, optional=True),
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
    _spec(
        "psi",
        "Pneumonia Severity Index (PSI)",
        "Pneumonia",
        "The Fine class and point total for community-acquired pneumonia.",
        _PSI_CITATION,
        [
            _number("age", "Age", unit="years", minimum=18, maximum=120),
            _choice(
                "sex",
                "Sex",
                [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}],
            ),
            _bool("nursing_home", "Nursing home resident"),
            _bool("neoplastic_disease", "Neoplastic disease"),
            _bool("liver_disease", "Liver disease"),
            _bool("congestive_heart_failure", "Congestive heart failure"),
            _bool("cerebrovascular_disease", "Cerebrovascular disease"),
            _bool("renal_disease", "Renal disease"),
            _bool("altered_mental_status", "Altered mental status"),
            _number("respiratory_rate", "Respiratory rate", unit="/min", minimum=0, maximum=80),
            _number("systolic_bp", "Systolic blood pressure", unit="mmHg", minimum=20, maximum=300),
            _number("temperature_c", "Temperature", unit="°C", minimum=25, maximum=45, step=0.1),
            _number("heart_rate", "Heart rate", unit="/min", minimum=20, maximum=300),
            _number("ph", "Arterial pH", unit="pH", minimum=6.5, maximum=8.0, step=0.01, optional=True),
            _number("bun_mg_dl", "Blood urea nitrogen", unit="mg/dL", minimum=0, maximum=200, optional=True),
            _number("sodium_mmol_l", "Sodium", unit="mmol/L", minimum=90, maximum=200, optional=True),
            _number("glucose_mg_dl", "Glucose", unit="mg/dL", minimum=0, maximum=1500, optional=True),
            _number("hematocrit_percent", "Haematocrit", unit="%", minimum=10, maximum=70, optional=True),
            _number("pao2_mmhg", "PaO₂", unit="mmHg", minimum=10, maximum=700, optional=True),
            _number("spo2_percent", "SpO₂", unit="%", minimum=50, maximum=100, optional=True),
            _bool("pleural_effusion", "Pleural effusion"),
        ],
        _psi,
        405,
    ),
    _spec(
        "qsofa",
        "qSOFA",
        "Sepsis",
        "The three bedside criteria of Sepsis-3 for a suspected infection.",
        _QSOFA_CITATION,
        [
            _bool("rr_ge_22", "Respiratory rate ≥ 22/min"),
            _bool("altered_mentation", "Altered mentation (GCS < 15)"),
            _bool("sbp_le_100", "Systolic BP ≤ 100 mmHg"),
        ],
        _qsofa,
        3,
    ),
    _spec(
        "spesi",
        "Simplified PESI (sPESI)",
        "Pulmonary embolism",
        "Six items that identify low-risk pulmonary embolism.",
        _SPESI_CITATION,
        [
            _bool("age_gt_80", "Age > 80 years"),
            _bool("cancer", "History of cancer"),
            _bool("chronic_cardiopulmonary", "Chronic cardiopulmonary disease"),
            _bool("heart_rate_ge_110", "Heart rate ≥ 110/min"),
            _bool("sbp_lt_100", "Systolic BP < 100 mmHg"),
            _bool("spo2_lt_90", "SpO₂ < 90 %"),
        ],
        _spesi,
        6,
    ),
    _spec(
        "geneva_revised",
        "Revised Geneva score",
        "Pulmonary embolism",
        "The revised Geneva pretest probability of pulmonary embolism.",
        _GENEVA_CITATION,
        [
            _bool("age_gt_65", "Age > 65 years"),
            _bool("previous_vte", "Previous DVT or PE"),
            _bool("surgery_or_fracture_1mo", "Surgery or fracture within 1 month"),
            _bool("active_malignancy", "Active malignancy"),
            _bool("unilateral_leg_pain", "Unilateral lower limb pain"),
            _bool("haemoptysis", "Haemoptysis"),
            _number("heart_rate", "Heart rate", unit="/min", minimum=20, maximum=300),
            _bool("leg_palpation_edema", "Pain on deep palpation and unilateral oedema"),
        ],
        _geneva_revised,
        22,
    ),
    _spec(
        "lights_criteria",
        "Light's criteria",
        "Pleural",
        "The pleural fluid protein and LDH criteria for an exudate.",
        _LIGHT_CITATION,
        [
            _number("pleural_protein_g_dl", "Pleural fluid protein", unit="g/dL", minimum=0.1, maximum=12, step=0.1),
            _number("serum_protein_g_dl", "Serum protein", unit="g/dL", minimum=0.1, maximum=15, step=0.1),
            _number("pleural_ldh_iu_l", "Pleural fluid LDH", unit="IU/L", minimum=1, maximum=5000),
            _number("serum_ldh_iu_l", "Serum LDH", unit="IU/L", minimum=1, maximum=5000),
            _number("serum_ldh_upper_limit_iu_l", "Serum LDH upper limit of normal", unit="IU/L", minimum=1, maximum=5000, optional=True),
        ],
        _lights_criteria,
        0,
    ),
    _spec(
        "rsbi",
        "Rapid shallow breathing index",
        "Ventilation",
        "Respiratory rate divided by tidal volume, for a weaning trial.",
        _RSBI_CITATION,
        [
            _number("respiratory_rate", "Respiratory rate", unit="/min", minimum=1, maximum=80),
            _number("tidal_volume_ml", "Tidal volume", unit="mL", minimum=50, maximum=2000),
        ],
        _rsbi,
        0,
    ),
    _spec(
        "rox_index",
        "ROX index",
        "Ventilation",
        "SpO₂/FiO₂ divided by respiratory rate, for high-flow nasal cannula.",
        _ROX_CITATION,
        [
            _number("spo2_percent", "SpO₂", unit="%", minimum=50, maximum=100),
            _number("fio2", "FiO₂", unit="%", minimum=21, maximum=100),
            _number("respiratory_rate", "Respiratory rate", unit="/min", minimum=1, maximum=80),
        ],
        _rox_index,
        0,
    ),
    _spec(
        "ards_berlin",
        "ARDS severity (Berlin)",
        "Ventilation",
        "The Berlin definition and severity of acute respiratory distress syndrome.",
        _ARDS_CITATION,
        [
            _bool(
                "within_one_week",
                "Within one week of a known insult or of new or worsening symptoms",
            ),
            _number("pao2_mmhg", "PaO₂", unit="mmHg", minimum=10, maximum=700),
            _number("fio2", "FiO₂", unit="%", minimum=21, maximum=100),
            _number("peep_cmh2o", "PEEP", unit="cmH₂O", minimum=0, maximum=40),
            _bool("bilateral_infiltrates", "Bilateral opacities on imaging"),
            _bool("alternative_explanation", "Fully explained by cardiac failure or fluid overload"),
        ],
        _ards_berlin,
        0,
    ),
    _spec(
        "dose_index",
        "DOSE index",
        "COPD",
        "Dyspnoea, obstruction, smoking and exacerbations in COPD.",
        _DOSE_CITATION,
        [
            _number("mmrc", "mMRC grade", unit="grade 0-4", minimum=0, maximum=4),
            _number("fev1_percent_predicted", "FEV₁ % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _bool("current_smoker", "Current smoker"),
            _number("exacerbations_past_year", "Exacerbations in the past year", unit="exacerbations/year", minimum=0, maximum=50),
        ],
        _dose_index,
        7,
    ),
    _spec(
        "cpi",
        "Composite Physiologic Index (CPI)",
        "Interstitial lung disease",
        "A continuous index of physiologic impairment in fibrotic disease.",
        _CPI_CITATION,
        [
            _number("dlco_percent_predicted", "DLCO % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("fvc_percent_predicted", "FVC % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("fev1_percent_predicted", "FEV₁ % predicted", unit="%", minimum=1, maximum=150, step=0.1),
        ],
        _cpi,
        100,
    ),
    _spec(
        "faced",
        "FACED score",
        "Bronchiectasis",
        "Five items that predict mortality in non-cystic fibrosis bronchiectasis.",
        _FACED_CITATION,
        [
            _number("fev1_percent_predicted", "FEV₁ % predicted", unit="%", minimum=1, maximum=150, step=0.1),
            _number("age", "Age", unit="years", minimum=18, maximum=110),
            _bool("pseudomonas_colonization", "Chronic Pseudomonas colonisation"),
            _number("lobes_involved", "Lobes involved", unit="lobes (0-5)", minimum=1, maximum=6),
            _number("mmrc", "mMRC grade", unit="grade 0-4", minimum=0, maximum=4),
        ],
        _faced,
        7,
    ),
    _spec(
        "osa_severity",
        "OSA severity (AHI)",
        "Sleep",
        "The AASM severity bands of the apnoea–hypopnoea index.",
        _AHI_CITATION,
        [
            _number("ahi", "Apnoea–hypopnoea index", unit="events/h", minimum=0, maximum=200, step=0.1),
        ],
        _osa_severity,
        0,
    ),
    _spec(
        "feno",
        "FeNO interpretation",
        "Asthma",
        "The adult ATS thresholds for exhaled nitric oxide.",
        _FENO_CITATION,
        [
            _number("feno_ppb", "FeNO", unit="ppb", minimum=0, maximum=300, step=1),
        ],
        _feno,
        0,
    ),
    _spec(
        "spirometry_pattern",
        "Spirometry pattern (ERS/ATS 2022)",
        "Function",
        "Obstruction, restriction and severity from the z-scores.",
        _SPIRO_PATTERN_CITATION,
        [
            _number("fev1_fvc_z", "FEV₁/FVC z-score", unit="z-score", minimum=-10, maximum=10, step=0.01),
            _number("fvc_z", "FVC z-score", unit="z-score", minimum=-10, maximum=10, step=0.01),
            _number("fev1_z", "FEV₁ z-score", unit="z-score", minimum=-10, maximum=10, step=0.01),
        ],
        _spirometry_pattern,
        0,
    ),
    _spec(
        "ecog",
        "ECOG performance status",
        "Lung cancer",
        "The six grades of the Eastern Cooperative Oncology Group.",
        _ECOG_CITATION,
        [
            _number("ecog", "ECOG grade", unit="grade 0-5", minimum=0, maximum=5),
        ],
        _ecog,
        5,
    ),
    _spec(
        "who_fc",
        "WHO functional class",
        "Pulmonary hypertension",
        "The four functional classes of the World Health Organization.",
        _WHO_FC_CITATION,
        [
            _number("who_fc", "WHO functional class", unit="grade 0-4", minimum=1, maximum=4),
        ],
        _who_fc,
        4,
    ),
    _spec(
        "tnm_lung",
        "Lung cancer TNM stage (8th)",
        "Lung cancer",
        "The IASLC eighth edition stage group from T, N and M.",
        _TNM_CITATION,
        [
            _choice(
                "t_stage",
                "Primary tumour (T)",
                [
                    {"value": "tis", "label": "Tis"},
                    {"value": "t1a", "label": "T1a"},
                    {"value": "t1b", "label": "T1b"},
                    {"value": "t1c", "label": "T1c"},
                    {"value": "t2a", "label": "T2a"},
                    {"value": "t2b", "label": "T2b"},
                    {"value": "t3", "label": "T3"},
                    {"value": "t4", "label": "T4"},
                ],
            ),
            _choice(
                "n_stage",
                "Regional nodes (N)",
                [
                    {"value": "n0", "label": "N0"},
                    {"value": "n1", "label": "N1"},
                    {"value": "n2", "label": "N2"},
                    {"value": "n3", "label": "N3"},
                ],
            ),
            _choice(
                "m_stage",
                "Distant metastasis (M)",
                [
                    {"value": "m0", "label": "M0"},
                    {"value": "m1a", "label": "M1a"},
                    {"value": "m1b", "label": "M1b"},
                    {"value": "m1c", "label": "M1c"},
                ],
            ),
        ],
        _tnm_lung,
        0,
    ),
    _spec(
        "acid_base_solver",
        "Acid-base solver",
        "Gas exchange",
        "Winter's formula, the anion gap, the delta ratio and the A-a gradient.",
        _ACID_BASE_CITATION,
        [
            _number("ph", "Arterial pH", unit="pH", minimum=6.5, maximum=8.0, step=0.01),
            _number("paco2_mmhg", "PaCO₂", unit="mmHg", minimum=10, maximum=150, step=0.1),
            _number("hco3_mmol_l", "Bicarbonate", unit="mmol/L", minimum=1, maximum=60, step=0.1),
            _number("sodium_mmol_l", "Sodium", unit="mmol/L", minimum=90, maximum=200),
            _number("chloride_mmol_l", "Chloride", unit="mmol/L", minimum=60, maximum=160),
            _number(
                "albumin_g_dl", "Albumin", unit="g/dL", minimum=1, maximum=6, step=0.1,
                optional=True,
            ),
            _number(
                "pao2_mmhg", "PaO₂", unit="mmHg", minimum=10, maximum=700, step=0.1,
                optional=True,
            ),
            _number(
                "fio2", "FiO₂ (0.21 or 21 %)", unit="% or fraction", minimum=0.21, maximum=100, step=0.01,
                optional=True,
            ),
            _number(
                "barometric_pressure_mmhg", "Barometric pressure", unit="mmHg",
                minimum=400, maximum=800, optional=True, default=760,
            ),
        ],
        _tool("acid_base_solver"),
        1,
    ),
    _spec(
        "smoking_history",
        "Smoking history and Fagerström score",
        "Smoking",
        "The exposure in pack-years and the dependence on nicotine.",
        _FAGERSTROM_CITATION,
        [
            _number("cigarettes_per_day", "Cigarettes per day", unit="cigarettes/day", minimum=1, maximum=100),
            _number("years_smoking", "Years of smoking", unit="years", minimum=0, maximum=80),
            _choice(
                "time_to_first_cigarette",
                "Time to the first cigarette of the day",
                [
                    {"value": "5 or less", "label": "Within 5 minutes"},
                    {"value": "6 to 30", "label": "6 to 30 minutes"},
                    {"value": "31 to 60", "label": "31 to 60 minutes"},
                    {"value": "more than 60", "label": "More than 60 minutes"},
                ],
            ),
            _bool("smoke_more_often_now", "Smokes more often now than in the past"),
            _bool("hardest_to_give_up", "Hardest cigarette of the day to give up"),
            _bool("smoke_when_ill", "Smokes when ill"),
        ],
        _tool("smoking_history"),
        10,
    ),
    _spec(
        "cockcroft_gault",
        "Creatinine clearance (Cockcroft-Gault)",
        "Renal function",
        "The creatinine clearance estimated from the body weight and the creatinine.",
        _COCKCROFT_CITATION,
        [
            _number("age", "Age", unit="years", minimum=18, maximum=120),
            _number("weight_kg", "Weight", unit="kg", minimum=20, maximum=300, step=0.1),
            _choice(
                "sex",
                "Sex",
                [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}],
            ),
            _number(
                "creatinine_mg_dl", "Serum creatinine", unit="mg/dL",
                minimum=0.1, maximum=20, step=0.01,
            ),
        ],
        _tool("cockcroft_gault"),
        1,
    ),
    _spec(
        "ckd_epi_2021",
        "eGFR (CKD-EPI 2021)",
        "Renal function",
        "The estimated glomerular filtration rate of the 2021 equation, without race.",
        _CKD_EPI_CITATION,
        [
            _number(
                "creatinine_mg_dl", "Serum creatinine", unit="mg/dL",
                minimum=0.1, maximum=20, step=0.01,
            ),
            _number("age", "Age", unit="years", minimum=18, maximum=120),
            _choice(
                "sex",
                "Sex",
                [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}],
            ),
        ],
        _tool("ckd_epi_2021"),
        1,
    ),
    _spec(
        "volume_doubling_time",
        "Volume doubling time",
        "Imaging",
        "The time a measured volume needs to double between two examinations.",
        _VDT_CITATION,
        [
            _number("baseline_volume_mm3", "Baseline volume", unit="mm³", minimum=0.01, step=0.1),
            _number("followup_volume_mm3", "Follow-up volume", unit="mm³", minimum=0.01, step=0.1),
            _number(
                "interval_days", "Interval between the examinations", unit="days",
                minimum=1, maximum=3650,
            ),
        ],
        _tool("volume_doubling_time"),
        1,
    ),
    _spec(
        "ct_cardiac_ratios",
        "CT cardiac ratios",
        "Imaging",
        "The RV/LV diameter ratio and the pulmonary artery to aorta ratio.",
        _CARDIAC_RATIO_CITATION,
        [
            _number(
                "rv_diameter_mm", "Right ventricle, maximal diameter", unit="mm",
                minimum=1, maximum=300, step=0.1,
            ),
            _number(
                "lv_diameter_mm", "Left ventricle, maximal diameter", unit="mm",
                minimum=1, maximum=300, step=0.1,
            ),
            _number(
                "pa_diameter_mm", "Main pulmonary artery, diameter", unit="mm",
                minimum=1, maximum=100, step=0.1,
            ),
            _number(
                "aorta_diameter_mm", "Ascending aorta, diameter", unit="mm",
                minimum=1, maximum=100, step=0.1,
            ),
        ],
        _tool("ct_cardiac_ratios"),
        1,
    ),
    _spec(
        "lus_bline_score",
        "Lung ultrasound B-line score",
        "Point-of-care ultrasound",
        "The B-line score of the eight-zone protocol.",
        _LUS_CITATION,
        [
            _number("b_lines_zone1", "Zone 1 (right upper)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone2", "Zone 2 (right lower)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone3", "Zone 3 (right anterior)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone4", "Zone 4 (right lateral)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone5", "Zone 5 (left upper)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone6", "Zone 6 (left lower)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone7", "Zone 7 (left anterior)", unit="B-lines", minimum=0, maximum=20),
            _number("b_lines_zone8", "Zone 8 (left lateral)", unit="B-lines", minimum=0, maximum=20),
        ],
        _tool("lus_bline_score"),
        24,
    ),
    _spec(
        "mdr_classification",
        "Multidrug resistance classification",
        "Infection",
        "MDR, XDR and PDR from the susceptibility of the isolate.",
        _MDR_CITATION,
        [
            _number("categories_tested", "Antimicrobial categories tested", unit="count", minimum=1, maximum=20),
            _number(
                "categories_non_susceptible", "Categories with a non-susceptible isolate", unit="count",
                minimum=0, maximum=20,
            ),
            _bool("non_susceptible_carbapenems", "Non-susceptible to at least one carbapenem"),
            _bool("non_susceptible_cephalosporins", "Non-susceptible to at least one cephalosporin"),
            _bool("non_susceptible_fluoroquinolones", "Non-susceptible to at least one fluoroquinolone"),
            _bool("non_susceptible_to_every_agent", "Non-susceptible to every agent of every category"),
        ],
        _tool("mdr_classification"),
        1,
    ),
    _spec(
        "cpap_adherence",
        "PAP adherence",
        "Sleep",
        "The four-hour and seventy-per-cent criterion of positive airway pressure therapy.",
        _CPAP_CITATION,
        [
            _number("nights_used", "Nights the device was used", unit="nights", minimum=1, maximum=365),
            _number("nights_over_4_hours", "Nights with at least four hours of use", unit="nights", minimum=0, maximum=365),
            _number(
                "average_hours_per_night", "Mean use per night", unit="h",
                minimum=0, maximum=24, step=0.1,
            ),
            _number("ahi", "Residual AHI on therapy", unit="events/h", minimum=0, maximum=200, step=0.1),
        ],
        _tool("cpap_adherence"),
        100,
    ),
    _spec(
        "pbw_ardsnet",
        "ARDSNet predicted body weight",
        "Critical care",
        "The predicted body weight that the tidal volume of the ARDSNet trial was set from.",
        _PBW_CITATION,
        [
            _number("height_cm", "Height", unit="cm", minimum=100, maximum=220, step=0.1),
            _choice(
                "sex",
                "Sex",
                [{"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}],
            ),
        ],
        _pbw_ardsnet,
        1,
    ),
    _spec(
        "ardsnet_low_vt",
        "ARDSNet low tidal volume",
        "Critical care",
        "The tidal volume of the ARDSNet protocol and whether the plateau pressure allows it.",
        _ARDSNET_VT_CITATION,
        [
            _number("pbw_kg", "Predicted body weight", unit="kg", minimum=30, maximum=120, step=0.1),
            _number(
                "plateau_pressure_cm_h2o", "Plateau pressure", unit="cm H₂O",
                minimum=5, maximum=60, step=0.1,
            ),
            _bool(
                "severe_dyspnoea",
                "Severe dyspnoea",
                help_text="The protocol allows the tidal volume to be raised above 6 mL/kg when the patient is severely dyspnoeic and the plateau pressure stays at 30 cm H₂O or less.",
            ),
        ],
        _ardsnet_low_vt,
        1,
    ),
    _spec(
        "driving_pressure",
        "Driving pressure",
        "Critical care",
        "The driving pressure of the respiratory system and the compliance it was derived from.",
        _DRIVING_PRESSURE_CITATION,
        [
            _number("tidal_volume_ml", "Tidal volume", unit="mL", minimum=50, maximum=1500),
            _number(
                "plateau_pressure_cm_h2o", "Plateau pressure", unit="cm H₂O",
                minimum=5, maximum=60, step=0.1,
            ),
            _number("peep_cm_h2o", "PEEP", unit="cm H₂O", minimum=0, maximum=30, step=0.1),
        ],
        _driving_pressure,
        1,
    ),
    _spec(
        "static_compliance",
        "Compliance of the respiratory system",
        "Critical care",
        "The compliance of the respiratory system from the tidal volume, the plateau pressure and the PEEP.",
        _COMPLIANCE_CITATION,
        [
            _number("tidal_volume_ml", "Tidal volume", unit="mL", minimum=50, maximum=1500),
            _number(
                "plateau_pressure_cm_h2o", "Plateau pressure", unit="cm H₂O",
                minimum=5, maximum=60, step=0.1,
            ),
            _number("peep_cm_h2o", "PEEP", unit="cm H₂O", minimum=0, maximum=30, step=0.1),
            _bool(
                "total_peep_measured",
                "The PEEP was measured during an end-expiratory hold",
                help_text="The compliance with the total PEEP is the compliance of the respiratory system. The compliance with the applied PEEP is the static compliance of the lung. They are not the same number.",
            ),
        ],
        _static_compliance,
        1,
    ),
    _spec(
        "ltot_bts",
        "Home oxygen criteria (BTS)",
        "Critical care",
        "Whether the British Thoracic Society criteria for an assessment for home oxygen are met.",
        _BTS_LTOT_CITATION,
        [
            _number("pao2_kpa", "Resting PaO₂", unit="kPa", minimum=3, maximum=20, step=0.1),
            _number(
                "haematocrit_percent", "Haematocrit", unit="%",
                minimum=10, maximum=70, step=0.1, optional=True,
                help_text="The guideline uses a haematocrit of 55 % or more for the polycythaemia of the 7.3 to 8.0 kPa band.",
            ),
            _bool("peripheral_oedema", "Peripheral oedema"),
            _bool("polycythaemia", "Polycythaemia"),
            _bool("pulmonary_hypertension", "Pulmonary hypertension"),
            _bool(
                "stable_copd",
                "The patient is in the stable state the guideline describes",
                help_text="The guideline describes stable COPD. The assessment needs at least eight weeks of stability after the last exacerbation.",
            ),
        ],
        _ltot_bts,
        1,
    ),
    _spec(
        "rapid_pleural",
        "RAPID score of a pleural infection",
        "Critical care",
        "The risk of a poor outcome at the presentation of a pleural infection.",
        _RAPID_CITATION,
        [
            _number(
                "bun_mg_dl", "Blood urea nitrogen", unit="mg/dL",
                minimum=1, maximum=200, step=0.1, optional=True,
            ),
            _number("age_years", "Age", unit="years", minimum=1, maximum=120, optional=True),
            _bool("purulence", "Frank pus in the pleural fluid"),
            _bool("chest_source", "The chest is the source of the infection"),
            _bool("not_eating", "The patient is not eating"),
        ],
        _rapid_pleural,
        7,
    ),
    _spec(
        "fleischner_nodule",
        "Fleischner follow-up of an incidental nodule",
        "Imaging",
        "What the Fleischner table says to do with a nodule that was found by accident.",
        _FLEISCHNER_CITATION,
        [
            _number("age_years", "Age", unit="years", minimum=18, maximum=120),
            _choice(
                "nodule_type",
                "Type of the nodule",
                [
                    {"value": "solid", "label": "Single solid"},
                    {"value": "multiple_solid", "label": "Multiple solid"},
                    {"value": "ground_glass", "label": "Pure ground-glass"},
                    {"value": "part_solid", "label": "Part-solid"},
                ],
            ),
            _number(
                "nodule_size_mm", "Size of the nodule", unit="mm",
                minimum=1, maximum=100, step=0.1,
            ),
            _bool(
                "risk_factors",
                "A risk factor is present",
                help_text="A history of cancer, a known cancer, a history of thoracic surgery, a history of emphysema, or a known immunosuppression.",
            ),
        ],
        _fleischner_nodule,
        1,
    ),
    _spec(
        "ppf_progression",
        "Progressive pulmonary fibrosis criteria",
        "Imaging",
        "Whether the criteria of a progressive fibrosing disease are met.",
        _PPF_CITATION,
        [
            _number("fvc_measured_ml", "FVC, this examination", unit="mL", minimum=100, maximum=10000, optional=True),
            _number("fvc_predicted_ml", "FVC, predicted", unit="mL", minimum=100, maximum=10000, optional=True),
            _number("fvc_previous_measured_ml", "FVC, previous examination", unit="mL", minimum=100, maximum=10000, optional=True),
            _number("fvc_previous_predicted_ml", "FVC, previous predicted", unit="mL", minimum=100, maximum=10000, optional=True),
            _number("dlco_measured", "DLCO, this examination", unit="mL/min/mmHg", minimum=0.1, maximum=40, step=0.1, optional=True),
            _number("dlco_predicted", "DLCO, predicted", unit="mL/min/mmHg", minimum=0.1, maximum=40, step=0.1, optional=True),
            _number("dlco_previous_measured", "DLCO, previous examination", unit="mL/min/mmHg", minimum=0.1, maximum=40, step=0.1, optional=True),
            _number("dlco_previous_predicted", "DLCO, previous predicted", unit="mL/min/mmHg", minimum=0.1, maximum=40, step=0.1, optional=True),
            _number("ct_extent_percent", "Extent of the fibrosis on the high-resolution CT", unit="%", minimum=0, maximum=100, step=0.1, optional=True),
            _number("previous_ct_extent_percent", "Extent of the fibrosis on the previous high-resolution CT", unit="%", minimum=0, maximum=100, step=0.1, optional=True),
            _number("months_between", "Months between the two examinations", unit="months", minimum=1, maximum=60, optional=True),
        ],
        _ppf_progression,
        3,
    ),
    _spec(
        "asthma_biologic",
        "Asthma biologic response thresholds",
        "Asthma",
        "Which asthma biologics the published response thresholds point at.",
        _ASTHMA_BIOLOGIC_CITATION,
        [
            _number(
                "eosinophils_per_ul", "Eosinophil count", unit="cells/µL",
                minimum=0, maximum=5000, optional=True,
            ),
            _number("feno_ppb", "FeNO", unit="ppb", minimum=0, maximum=300, optional=True),
            _number(
                "total_ige_iu_ml", "Total IgE", unit="IU/mL",
                minimum=1, maximum=5000, optional=True,
            ),
            _bool(
                "perennial_allergen",
                "A perennial allergen is present",
                optional=True,
                help_text="The anti-IgE threshold needs a perennial allergen.",
            ),
        ],
        _asthma_biologic,
        3,
    ),
    # -- the reference values of the lung function tests ---------------------
    _spec(
        "dlco_gli2017",
        "Reference values of the diffusion capacity (GLI-2017)",
        "Function",
        "The predicted DLCO, KCO, TLCO and alveolar volume of the GLI-2017 tables.",
        _GLI_2017_CITATION,
        [
            _number("age_years", "Age", unit="years", minimum=5, maximum=90, step=0.25),
            _choice(
                "sex",
                "Sex",
                [
                    {"value": "female", "label": "Female"},
                    {"value": "male", "label": "Male"},
                ],
            ),
            _number("height_cm", "Height", unit="cm", minimum=100, maximum=220, step=0.1),
            _number(
                "dlco_measured", "Measured DLCO", unit="mL/min/mmHg",
                minimum=0.1, maximum=40, step=0.1, optional=True,
            ),
            _number(
                "haemoglobin_g_dl", "Haemoglobin", unit="g/dL",
                minimum=3, maximum=20, step=0.1, optional=True,
                help_text="The predicted value is adjusted for the haemoglobin, the way the ATS/ERS 2017 standard asks.",
            ),
        ],
        _dlco_gli2017,
        0,
    ),
    _spec(
        "lung_volumes_gli2021",
        "Reference values of the lung volumes (GLI-2021)",
        "Function",
        "The predicted FRC, TLC, RV, RV/TLC, ERV, IC and VC of the GLI-2021 tables.",
        _GLI_2021_CITATION,
        [
            _number("age_years", "Age", unit="years", minimum=5, maximum=80, step=0.25),
            _choice(
                "sex",
                "Sex",
                [
                    {"value": "female", "label": "Female"},
                    {"value": "male", "label": "Male"},
                ],
            ),
            _number("height_cm", "Height", unit="cm", minimum=100, maximum=220, step=0.1),
        ],
        _lung_volumes_gli2021,
        0,
    ),
    _spec(
        "spirometry_gli_global",
        "Race-neutral reference values of the spirometry (GLI global 2022)",
        "Function",
        "The predicted FEV₁, FVC and ratio of the race-neutral equations of 2022.",
        _GLI_GLOBAL_2022_CITATION,
        [
            _number("age_years", "Age", unit="years", minimum=3, maximum=95, step=0.25),
            _choice(
                "sex",
                "Sex",
                [
                    {"value": "female", "label": "Female"},
                    {"value": "male", "label": "Male"},
                ],
            ),
            _number("height_cm", "Height", unit="cm", minimum=90, maximum=230, step=0.1),
        ],
        _spirometry_gli_global,
        0,
    ),
    _spec(
        "flow_reference_hankinson",
        "Reference values of the peak flow and of the FEF25-75 (Hankinson 1999)",
        "Function",
        "The predicted peak flow and FEF25-75 of the tables of 1999.",
        _HANKINSON_1999_CITATION,
        [
            _number("age_years", "Age", unit="years", minimum=8, maximum=80, step=1),
            _choice(
                "sex",
                "Sex",
                [
                    {"value": "female", "label": "Female"},
                    {"value": "male", "label": "Male"},
                ],
            ),
            _number("height_cm", "Height", unit="cm", minimum=114, maximum=196, step=0.1,
                    help_text="The tables of 1999 cover a range of heights that depends on the sex, the ethnic group and the age group, and the rule refuses a height outside the range of the table it would use."),
            _choice(
                "ethnicity",
                "Ethnic group of the tables of 1999",
                [
                    {"value": "caucasian", "label": "White (the Caucasian tables)"},
                    {"value": "african_american", "label": "Black (the African-American tables)"},
                    {"value": "mexican_american", "label": "Mexican American"},
                ],
            ),
            _number(
                "peak_flow_l_s", "Measured peak flow", unit="L/s",
                minimum=0.5, maximum=20, step=0.1, optional=True,
            ),
            _number(
                "fef25_75_l_s", "Measured FEF25-75", unit="L/s",
                minimum=0.1, maximum=15, step=0.1, optional=True,
            ),
        ],
        _flow_reference_hankinson,
        0,
    ),
]

_SPECS: Dict[str, Dict[str, Any]] = {spec["id"]: spec for spec in _SPEC_LIST}

SCORE_IDS: List[str] = [spec["id"] for spec in _SPEC_LIST]


def registry() -> List[Dict[str, Any]]:
    """Every score, with the form the app draws. No callables."""
    described = []
    for spec in _SPEC_LIST:
        entry = {key: value for key, value in spec.items() if key != "compute"}
        rights = INSTRUMENT_RIGHTS.get(spec["id"])
        if rights:
            entry["rights"] = dict(rights)
        described.append(entry)
    return described


def score_spec(score_id: str) -> Dict[str, Any]:
    """One score's description, without the callable."""
    spec = _SPECS.get(score_id)
    if spec is None:
        raise KeyError(score_id)
    described = {key: value for key, value in spec.items() if key != "compute"}
    rights = INSTRUMENT_RIGHTS.get(score_id)
    if rights:
        described["rights"] = dict(rights)
    return described


def compute(score_id: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Compute one score from its inputs.

    Raises ``KeyError`` for an unknown score and ``ValueError`` for an
    input that is missing, out of range, of the wrong type or of a unit
    that cannot be right. The API turns both into a 4xx answer; nothing
    is silently defaulted.

    The unit of an input is checked **before** the rule runs, so a value
    that was entered in the wrong unit is refused instead of being
    turned into a wrong number. A value that carries its unit
    (``"800 umol/L"``, ``"6.7 kPa"``) is converted into the unit the
    rule expects before it is checked.
    """
    spec = _SPECS.get(score_id)
    if spec is None:
        raise KeyError(score_id)
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an object")
    converted = normalise_inputs(score_id, inputs)
    check_units(score_id, converted)
    return spec["compute"](converted)
