"""Clinical tools that are calculators rather than scores.

Most of the rules in :mod:`clinical.scores` add points and end in a
band. The tools here do not: they solve an equation, measure a ratio or
read a category out of a set of findings. They live in their own module
because their arithmetic is not the arithmetic of a score, and because
each one carries the citation of the paper or the standard it follows.

Every function returns the same dictionary, and ``clinical.scores``
wraps it in the result the app draws:

``score``
    the number, or ``None`` when the tool reports a class rather than a
    number
``band``
    what the tool says
``detail``
    the sentence the clinician reads
``components``
    the arithmetic, one row per step, so the reader can check it
``notes``
    the limits of the rule
``extra``
    the fields the app shows next to the number

The rule of the project applies here as everywhere: a value that was
not measured is absent. A tool that needs a value says that the value
is required instead of assuming one.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


class MissingInput(ValueError):
    """A required value was not entered."""


def _num(
    inputs: Dict[str, Any],
    input_id: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    required: bool = True,
    default: Optional[float] = None,
) -> Optional[float]:
    """One number of the inputs, or ``None`` when it was not measured."""
    value = inputs.get(input_id)
    if value is None or value == "":
        if required:
            raise MissingInput(f"{input_id} is required")
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise MissingInput(f"{input_id} is not a number")
    if minimum is not None and number < minimum:
        raise MissingInput(f"{input_id} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise MissingInput(f"{input_id} must be at most {maximum}")
    return number


def _flag(inputs: Dict[str, Any], input_id: str) -> bool:
    value = inputs.get(input_id)
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "yes", "1", "y"}


def _choice(inputs: Dict[str, Any], input_id: str, allowed: List[str]) -> Optional[str]:
    value = inputs.get(input_id)
    if value is None or value == "":
        return None
    text = str(value).strip()
    if text not in allowed:
        raise MissingInput(f"{input_id} must be one of {', '.join(allowed)}")
    return text


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


# ---------------------------------------------------------------------------
# Acid-base
# ---------------------------------------------------------------------------


def acid_base_solver(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Winter's formula, the anion gap, the delta ratio and the A-a gradient."""
    ph = _num(inputs, "ph", minimum=6.5, maximum=8.0)
    paco2 = _num(inputs, "paco2_mmhg", minimum=10, maximum=150)
    hco3 = _num(inputs, "hco3_mmol_l", minimum=1, maximum=60)
    sodium = _num(inputs, "sodium_mmol_l", minimum=90, maximum=200)
    chloride = _num(inputs, "chloride_mmol_l", minimum=60, maximum=160)
    albumin = _num(inputs, "albumin_g_dl", minimum=1, maximum=6, required=False)
    pao2 = _num(inputs, "pao2_mmhg", minimum=10, maximum=700, required=False)
    fio2 = _num(inputs, "fio2", minimum=0.21, maximum=100, required=False)
    barometric = _num(
        inputs, "barometric_pressure_mmhg", minimum=400, maximum=800,
        required=False, default=760,
    )

    # Winter's formula (Albert, Dell and Winters, 1967): the expected
    # PaCO2 of a metabolic acidosis.
    expected_paco2 = 1.5 * hco3 + 8
    if paco2 > expected_paco2 + 2:
        compensation = "a concurrent respiratory acidosis"
    elif paco2 < expected_paco2 - 2:
        compensation = "a concurrent respiratory alkalosis"
    else:
        compensation = "an appropriate respiratory compensation"

    anion_gap = sodium - (chloride + hco3)
    corrected_gap = anion_gap
    if albumin is not None:
        corrected_gap = anion_gap + 2.5 * (4 - albumin)

    components: List[Dict[str, Any]] = [
        {
            "label": "Winter's formula: expected PaCO₂",
            "points": None,
            "detail": f"{_round(expected_paco2, 1)} ± 2 mmHg",
        },
        {
            "label": "PaCO₂",
            "points": None,
            "detail": f"{_round(paco2, 1)} mmHg",
        },
        {
            "label": "Anion gap",
            "points": None,
            "detail": (
                f"{_round(corrected_gap, 1)} mmol/L"
                + (
                    f" (corrected for albumin {albumin} g/dL)"
                    if albumin is not None
                    else " (not corrected for albumin)"
                )
            ),
        },
    ]

    delta_ratio = None
    delta_detail = "not computed: the anion gap is not elevated"
    if hco3 >= 22:
        delta_detail = "not computed: there is no metabolic acidosis"
    elif corrected_gap <= 12:
        delta_detail = "not computed: the anion gap is not elevated"
    else:
        # Delta ratio = (anion gap - 12) / (24 - bicarbonate): the rise in
        # the anion gap over the fall in bicarbonate (Rose and Post). The
        # albumin-corrected gap is used on both sides of the decision so the
        # ratio is computed from the same gap that was called elevated.
        delta_ratio = (corrected_gap - 12) / (24 - hco3)
        # The delta ratio table of Rose and Post: below 0.4 the acidosis is
        # purely hyperchloraemic; 0.4 to 1.0 is a mixed normal gap and high
        # gap acidosis; 1.0 to 2.0 is a pure high gap acidosis; above 2.0 the
        # bicarbonate fell less than the gap rose, which means a metabolic
        # alkalosis is running alongside.
        if delta_ratio < 0.4:
            delta_detail = "a pure normal anion gap (hyperchloraemic) metabolic acidosis"
        elif delta_ratio < 1.0:
            delta_detail = "a mixed normal anion gap and high anion gap metabolic acidosis"
        elif delta_ratio <= 2.0:
            delta_detail = "a pure high anion gap metabolic acidosis"
        else:
            delta_detail = "a high anion gap metabolic acidosis with a metabolic alkalosis"
    components.append(
        {
            "label": "Delta ratio",
            "points": None,
            "detail": (
                f"{_round(delta_ratio, 2)} — {delta_detail} "
                f"((anion gap − 12) ÷ (24 − bicarbonate))"
                if delta_ratio is not None
                else delta_detail
            ),
        }
    )

    if ph < 7.35:
        if hco3 < 22 and paco2 > 45:
            primary = "a mixed metabolic and respiratory acidosis"
        elif hco3 < 22:
            primary = "metabolic acidosis"
        elif paco2 > 45:
            primary = "respiratory acidosis"
        else:
            primary = "an acidaemia without a clear primary disorder"
    elif ph > 7.45:
        if hco3 > 26 and paco2 < 35:
            primary = "a mixed metabolic and respiratory alkalosis"
        elif hco3 > 26:
            primary = "metabolic alkalosis"
        elif paco2 < 35:
            primary = "respiratory alkalosis"
        else:
            primary = "an alkalaemia without a clear primary disorder"
    else:
        # A normal pH does not mean a normal blood gas: a compensation can
        # hold the pH in range while the bicarbonate or the PaCO2 is not.
        if hco3 < 22 and paco2 < 35:
            primary = (
                "a compensated metabolic acidosis or a compensated respiratory "
                "alkalosis"
            )
        elif hco3 > 26 and paco2 > 45:
            primary = (
                "a compensated metabolic alkalosis or a compensated respiratory "
                "acidosis"
            )
        elif hco3 < 22:
            primary = "metabolic acidosis with respiratory compensation"
        elif hco3 > 26:
            primary = "metabolic alkalosis with respiratory compensation"
        elif paco2 > 45:
            primary = "respiratory acidosis with renal compensation"
        elif paco2 < 35:
            primary = "respiratory alkalosis with renal compensation"
        else:
            primary = "no acid-base disorder"

    gradient = None
    if pao2 is not None and fio2 is not None:
        fraction = fio2 / 100 if fio2 > 1 else fio2
        alveolar = fraction * (barometric - 47) - paco2 / 0.8
        gradient = alveolar - pao2
        components.append(
            {
                "label": "Alveolar–arterial oxygen gradient",
                "points": None,
                "detail": f"{_round(gradient, 1)} mmHg (PAO₂ {_round(alveolar, 1)} mmHg)",
            }
        )

    detail = (
        f"The pH of {ph} with a bicarbonate of {_round(hco3, 1)} mmol/L and a PaCO₂ of "
        f"{_round(paco2, 1)} mmHg describes {primary}. Winter's formula expects a PaCO₂ of "
        f"{_round(expected_paco2, 1)} mmHg, which is {compensation}."
    )
    return {
        "score": None,
        "band": primary,
        "detail": detail,
        "components": components,
        "notes": [
            "Winter's formula describes the respiratory compensation of a metabolic "
            "acidosis. It does not describe the compensation of a metabolic "
            "alkalosis.",
            "The delta ratio separates a pure metabolic acidosis from a mixed one. It "
            "is not meaningful when the anion gap is normal. It uses the anion gap "
            "corrected for albumin when the albumin is known, because "
            "hypoalbuminaemia lowers the measured gap.",
            "A single blood gas does not distinguish a disorder of both arms from a "
            "disorder of one arm with an unmasked second disorder; a repeat sample "
            "and the history carry that.",
        ],
        "extra": {
            "score_display": primary,
            "score_unit": "disorder",
            "winter_expected_paco2": _round(expected_paco2, 1),
            "anion_gap": _round(corrected_gap, 1),
            "delta_ratio": None if delta_ratio is None else _round(delta_ratio, 2),
            "a_a_gradient": None if gradient is None else _round(gradient, 1),
        },
    }


# ---------------------------------------------------------------------------
# Smoking
# ---------------------------------------------------------------------------


_FAGERSTROM_TIME = {
    "5 or less": 3,
    "6 to 30": 2,
    "31 to 60": 1,
    "more than 60": 0,
}


def smoking_history(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Pack-years and the Fagerström score of nicotine dependence."""
    cigarettes = _num(inputs, "cigarettes_per_day", minimum=1, maximum=100)
    years = _num(inputs, "years_smoking", minimum=0, maximum=80)
    first = _choice(inputs, "time_to_first_cigarette", list(_FAGERSTROM_TIME))
    if first is None:
        raise MissingInput("time_to_first_cigarette is required")

    # A pack is twenty cigarettes.
    pack_years = cigarettes / 20 * years
    if cigarettes <= 10:
        per_day = 0
    elif cigarettes <= 20:
        per_day = 1
    elif cigarettes <= 30:
        per_day = 2
    else:
        per_day = 3

    points = _FAGERSTROM_TIME[first] + per_day
    if _flag(inputs, "smoke_more_often_now"):
        points += 1
    if _flag(inputs, "hardest_to_give_up"):
        points += 1
    if _flag(inputs, "smoke_when_ill"):
        points += 1

    if points <= 2:
        dependence = "very low dependence"
    elif points <= 4:
        dependence = "low dependence"
    elif points <= 6:
        dependence = "moderate dependence"
    else:
        dependence = "high dependence"

    return {
        "score": points,
        "band": dependence,
        "detail": (
            f"The exposure is {_round(pack_years, 1)} pack-years. The Fagerström score is "
            f"{points} of 10, which is {dependence}."
        ),
        "components": [
            {"label": "Pack-years", "points": None, "detail": f"{_round(pack_years, 1)}"},
            {
                "label": "Time to the first cigarette",
                "points": _FAGERSTROM_TIME[first],
                "detail": first,
            },
            {"label": "Cigarettes per day", "points": per_day, "detail": f"{_round(cigarettes)}"},
            {
                "label": "Smokes more often now",
                "points": 1 if _flag(inputs, "smoke_more_often_now") else 0,
                "detail": "yes" if _flag(inputs, "smoke_more_often_now") else "no",
            },
            {
                "label": "Hardest to give up",
                "points": 1 if _flag(inputs, "hardest_to_give_up") else 0,
                "detail": "yes" if _flag(inputs, "hardest_to_give_up") else "no",
            },
            {
                "label": "Smokes when ill",
                "points": 1 if _flag(inputs, "smoke_when_ill") else 0,
                "detail": "yes" if _flag(inputs, "smoke_when_ill") else "no",
            },
        ],
        "notes": [
            "A pack-year is the product of the packs smoked a day and the years of "
            "smoking, and a pack is twenty cigarettes. It describes the exposure, not "
            "the harm.",
            "The Fagerström score measures the dependence on nicotine, not the "
            "likelihood of quitting.",
        ],
        "extra": {
            "score_display": f"{points} / 10 · {_round(pack_years, 1)} pack-years",
            "score_unit": "points",
            "pack_years": _round(pack_years, 1),
        },
    }


# ---------------------------------------------------------------------------
# Renal function
# ---------------------------------------------------------------------------


def cockcroft_gault(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The creatinine clearance of Cockcroft and Gault."""
    age = _num(inputs, "age", minimum=18, maximum=120)
    weight = _num(inputs, "weight_kg", minimum=20, maximum=300)
    creatinine = _num(inputs, "creatinine_mg_dl", minimum=0.1, maximum=20)
    sex = _choice(inputs, "sex", ["female", "male"])
    if sex is None:
        raise MissingInput("sex is required")

    clearance = ((140 - age) * weight * (0.85 if sex == "female" else 1.0)) / (
        72 * creatinine
    )
    return {
        "score": _round(clearance, 1),
        "band": "estimated creatinine clearance",
        "detail": (
            f"The creatinine clearance is {_round(clearance, 1)} mL/min. The formula "
            f"uses the body weight that was entered; in oedema or ascites the ideal "
            f"body weight is the one to use."
        ),
        "components": [
            {"label": "(140 − age)", "points": None, "detail": _round(140 - age, 1)},
            {
                "label": "Weight",
                "points": None,
                "detail": f"{_round(weight, 1)} kg"
                + (" × 0.85 for a female patient" if sex == "female" else ""),
            },
            {"label": "Serum creatinine", "points": None, "detail": f"{_round(creatinine, 2)} mg/dL"},
            {"label": "Creatinine clearance", "points": None, "detail": f"{_round(clearance, 1)} mL/min"},
        ],
        "notes": [
            "The formula was derived in 1976 in patients with a creatinine clearance "
            "measured by urine collection. It estimates a clearance, not a filtration "
            "rate.",
            "The original equation uses actual body weight. In a patient with fluid "
            "overload the ideal body weight gives the more accurate estimate.",
            "The estimate is not valid in acute kidney injury, and it is not valid "
            "without a steady state of the creatinine.",
        ],
        "extra": {
            "score_display": f"{_round(clearance, 1)} mL/min",
            "score_unit": "mL/min",
        },
    }


def ckd_epi_2021(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The 2021 CKD-EPI creatinine equation, without the race coefficient."""
    age = _num(inputs, "age", minimum=18, maximum=120)
    creatinine = _num(inputs, "creatinine_mg_dl", minimum=0.1, maximum=20)
    sex = _choice(inputs, "sex", ["female", "male"])
    if sex is None:
        raise MissingInput("sex is required")

    if sex == "female":
        k, alpha, factor = 0.7, -0.241, 1.012
    else:
        k, alpha, factor = 0.9, -0.302, 1.0

    ratio = creatinine / k
    egfr = 142 * (min(ratio, 1) ** alpha) * (max(ratio, 1) ** -1.200) * (
        0.9938 ** age
    ) * factor

    if egfr >= 90:
        stage = "G1"
    elif egfr >= 60:
        stage = "G2"
    elif egfr >= 45:
        stage = "G3a"
    elif egfr >= 30:
        stage = "G3b"
    elif egfr >= 15:
        stage = "G4"
    else:
        stage = "G5"

    return {
        "score": _round(egfr, 1),
        "band": f"eGFR {stage}",
        "detail": (
            f"The estimated glomerular filtration rate is {_round(egfr, 1)} mL/min/1.73 m² "
            f"({stage}). A chronic kidney disease stage needs the abnormality to be "
            f"present for more than three months."
        ),
        "components": [
            {"label": "Serum creatinine", "points": None, "detail": f"{_round(creatinine, 2)} mg/dL"},
            {"label": "k", "points": None, "detail": f"{k}"},
            {"label": "α", "points": None, "detail": f"{alpha}"},
            {"label": "eGFR", "points": None, "detail": f"{_round(egfr, 1)} mL/min/1.73 m²"},
        ],
        "notes": [
            "The 2021 equation uses creatinine or cystatin C, and it does not use the "
            "race coefficient that the previous equation used.",
            "The stage of a chronic kidney disease is a statement about a patient, not "
            "about one sample: the abnormality has to persist for more than three "
            "months.",
            "The stage of the albuminuria (A1 to A3) is a second half of the "
            "classification and needs the urine albumin to creatinine ratio.",
        ],
        "extra": {
            "score_display": f"{_round(egfr, 1)} mL/min/1.73 m²",
            "score_unit": "mL/min/1.73 m²",
        },
    }


# ---------------------------------------------------------------------------
# Imaging
# ---------------------------------------------------------------------------


def volume_doubling_time(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The doubling time of a measured volume between two examinations."""
    baseline = _num(inputs, "baseline_volume_mm3", minimum=0.01)
    followup = _num(inputs, "followup_volume_mm3", minimum=0.01)
    interval = _num(inputs, "interval_days", minimum=1, maximum=3650)

    change = (followup - baseline) / baseline * 100
    components = [
        {"label": "Baseline volume", "points": None, "detail": f"{_round(baseline, 1)} mm³"},
        {"label": "Follow-up volume", "points": None, "detail": f"{_round(followup, 1)} mm³"},
        {"label": "Interval", "points": None, "detail": f"{_round(interval, 0)} days"},
        {"label": "Change", "points": None, "detail": f"{_round(change, 1)} %"},
    ]

    if followup == baseline:
        return {
            "score": None,
            "band": "no change",
            "detail": (
                "The volume did not change between the two examinations, so there is no "
                "doubling time to report."
            ),
            "components": components,
            "notes": [
                "A doubling time is the time a volume needs to double under exponential "
                "growth. A volume that did not change has no doubling time.",
                "The volumes have to come from the same segmentation of both "
                "examinations. A segmentation that moved changes the answer.",
            ],
            "extra": {"score_display": "no change", "score_unit": "days"},
        }

    doubling = math.log(2) * interval / math.log(followup / baseline)
    components.append(
        {
            "label": "Volume doubling time",
            "points": None,
            "detail": f"{_round(doubling, 1)} days",
        }
    )
    if doubling < 0:
        band = "the volume shrank"
        detail = (
            f"The volume fell by {_round(abs(change), 1)} % over {_round(interval, 0)} days, "
            f"which is a doubling time of {_round(doubling, 1)} days: the volume is "
            f"shrinking, not growing."
        )
    else:
        band = "the volume grew"
        detail = (
            f"The volume grew by {_round(change, 1)} % over {_round(interval, 0)} days. "
            f"At that rate it doubles every {_round(doubling, 1)} days."
        )
    return {
        "score": _round(doubling, 1),
        "band": band,
        "detail": detail,
        "components": components,
        "notes": [
            "The doubling time follows the exponential growth model. A nodule that "
            "grows in a different pattern has no doubling time in this sense.",
            "The volumes have to come from the same segmentation of both "
            "examinations. A segmentation that moved changes the answer.",
            "This tool reports the growth rate and nothing else. The threshold that "
            "separates a benign from an aggressive lesion depends on the type of the "
            "lesion and on the series that measured it, and the clinician reads it "
            "against the guideline of their own society.",
        ],
        "extra": {
            "score_display": f"{_round(doubling, 1)} days",
            "score_unit": "days",
        },
    }


def ct_cardiac_ratios(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The RV/LV diameter ratio and the pulmonary artery to aorta ratio."""
    rv = _num(inputs, "rv_diameter_mm", minimum=1, maximum=300)
    lv = _num(inputs, "lv_diameter_mm", minimum=1, maximum=300)
    pa = _num(inputs, "pa_diameter_mm", minimum=1, maximum=100)
    aorta = _num(inputs, "aorta_diameter_mm", minimum=1, maximum=100)

    rv_lv = rv / lv
    pa_aorta = pa / aorta
    if rv_lv >= 1.0:
        band = "the right ventricle is at least as wide as the left"
        strain = (
            "A right ventricle that is at least as wide as the left is the diameter "
            "criterion the European guidelines use for right ventricular dysfunction "
            "in acute pulmonary embolism."
        )
    else:
        band = "the right ventricle is narrower than the left"
        strain = (
            "The right ventricle is narrower than the left, which is below the "
            "diameter criterion for right ventricular dysfunction in acute pulmonary "
            "embolism."
        )
    return {
        "score": _round(rv_lv, 2),
        "band": band,
        "detail": (
            f"The right ventricle to left ventricle diameter ratio is {_round(rv_lv, 2)} "
            f"and the pulmonary artery to aorta diameter ratio is {_round(pa_aorta, 2)}. "
            f"{strain}"
        ),
        "components": [
            {"label": "RV diameter", "points": None, "detail": f"{_round(rv, 1)} mm"},
            {"label": "LV diameter", "points": None, "detail": f"{_round(lv, 1)} mm"},
            {"label": "RV/LV diameter ratio", "points": None, "detail": _round(rv_lv, 2)},
            {"label": "PA diameter", "points": None, "detail": f"{_round(pa, 1)} mm"},
            {"label": "Aorta diameter", "points": None, "detail": f"{_round(aorta, 1)} mm"},
            {
                "label": "PA/aorta diameter ratio",
                "points": None,
                "detail": _round(pa_aorta, 2),
            },
        ],
        "notes": [
            "Both ratios are measurements. They are read against the population that "
            "the cited studies used, and they do not make a diagnosis.",
            "A pulmonary artery to aorta ratio above 1 is the cut-off that the CT "
            "study of Hansmann and colleagues reported as associated with pulmonary "
            "hypertension. It is a screening measurement, not a diagnosis.",
            "The measurements should be made on the same slice and at the level the "
            "reader agrees on; the ratio changes with the level.",
        ],
        "extra": {
            "score_display": f"RV/LV {_round(rv_lv, 2)} · PA/Ao {_round(pa_aorta, 2)}",
            "score_unit": "ratio",
            "rv_lv_ratio": _round(rv_lv, 2),
            "pa_aorta_ratio": _round(pa_aorta, 2),
        },
    }


# ---------------------------------------------------------------------------
# Point-of-care ultrasound
# ---------------------------------------------------------------------------


def lus_bline_score(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The B-line score of the eight-zone protocol of Volpicelli."""
    counts: List[float] = []
    for zone in range(1, 9):
        counts.append(_num(inputs, f"b_lines_zone{zone}", minimum=0, maximum=20))
    points = [min(int(count), 3) for count in counts]
    total = sum(points)
    right_positive = sum(1 for index in range(4) if points[index] >= 3)
    left_positive = sum(1 for index in range(4, 8) if points[index] >= 3)

    components = [
        {
            "label": f"Zone {zone + 1}",
            "points": points[zone],
            "detail": f"{int(counts[zone])} B-line(s)",
        }
        for zone in range(8)
    ]
    components.append(
        {
            "label": "Total",
            "points": total,
            "detail": f"{total} of 24",
        }
    )

    if total == 0:
        band = "no B-line counted"
        detail = "No B-line was counted in any of the eight zones."
    elif right_positive >= 2 and left_positive >= 2:
        # Volpicelli's positive scan: at least two positive zones on each
        # side. One positive zone on one side is not the pattern.
        band = "interstitial syndrome"
        detail = (
            f"The B-line score is {total} of 24. Both hemithoraces carry at least two "
            f"positive zones ({right_positive} on the right, {left_positive} on the "
            f"left), which is the positive scan of Volpicelli's eight-zone protocol."
        )
    else:
        band = "B-lines without the bilateral pattern"
        detail = (
            f"The B-line score is {total} of 24, with {right_positive} positive zone(s) "
            f"on the right and {left_positive} on the left. The protocol calls a scan "
            f"positive when both hemithoraces carry at least two positive zones, so "
            f"this is not the bilateral pattern; B-lines in fewer zones are seen in "
            f"pneumonia, contusion and other focal causes."
        )
    return {
        "score": total,
        "band": band,
        "detail": detail,
        "components": components,
        "notes": [
            "The protocol scans four zones per hemithorax, between the parasternal, "
            "anterior axillary and posterior axillary lines, with the dividing line at "
            "the level of the third and fourth intercostal space.",
            "A zone is positive when three or more B-lines are counted in it, and a "
            "zone contributes at most three points.",
            "B-lines are not a disease. They are seen in pulmonary oedema, in "
            "pneumonia, in fibrosis, in pulmonary hypertension and in other causes of "
            "an interstitial syndrome.",
            "The eight-zone protocol is the published one. Protocols that score twelve "
            "zones exist in research, and their score is not this score.",
        ],
        "extra": {
            "score_display": f"{total} / 24",
            "score_unit": "points",
        },
    }


# ---------------------------------------------------------------------------
# Infection
# ---------------------------------------------------------------------------


def mdr_classification(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The MDR, XDR and PDR definitions of Magiorakos and colleagues."""
    tested = _num(inputs, "categories_tested", minimum=1, maximum=20)
    non_susceptible = _num(inputs, "categories_non_susceptible", minimum=0, maximum=20)
    if non_susceptible > tested:
        raise MissingInput(
            "categories_non_susceptible cannot be larger than categories_tested"
        )

    every_agent = _flag(inputs, "non_susceptible_to_every_agent")

    # Magiorakos and colleagues: MDR is non-susceptibility to at least one
    # agent in three or more categories; XDR is non-susceptibility to at
    # least one agent in all but two or fewer categories; PDR is
    # non-susceptibility to every agent of every category.
    mdr = non_susceptible >= 3
    xdr = mdr and non_susceptible >= tested - 2
    pdr = xdr and non_susceptible == tested and every_agent

    if pdr:
        band = "pan-drug-resistant (PDR)"
    elif xdr:
        band = "extensively drug-resistant (XDR)"
    elif mdr:
        band = "multidrug-resistant (MDR)"
    else:
        band = "not multidrug-resistant"

    return {
        "score": None,
        "band": band,
        "detail": (
            f"The isolate is non-susceptible in {int(non_susceptible)} of "
            f"{int(tested)} antimicrobial categories. {band.capitalize()} under the "
            f"definitions of Magiorakos and colleagues."
        ),
        "components": [
            {"label": "Categories tested", "points": None, "detail": f"{int(tested)}"},
            {
                "label": "Categories with a non-susceptible isolate",
                "points": None,
                "detail": f"{int(non_susceptible)}",
            },
            {
                "label": "Every agent of every category non-susceptible",
                "points": None,
                "detail": "yes" if every_agent else "no",
            },
        ],
        "notes": [
            "The definition needs the susceptibility of every agent of every category "
            "that was tested. A category that was not tested is not a category the "
            "isolate is susceptible in.",
            "MDR means non-susceptibility to at least one agent in three or more "
            "antimicrobial categories. XDR means non-susceptibility to at least one "
            "agent in all but two or fewer categories. PDR means non-susceptibility to "
            "every agent in every category.",
            "The definitions describe the isolate, not the treatment. The choice of an "
            "agent follows the local guidance and the patient.",
        ],
        "extra": {"score_display": band, "score_unit": "class"},
    }


# ---------------------------------------------------------------------------
# Sleep
# ---------------------------------------------------------------------------


def cpap_adherence(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """PAP adherence under the four-hour and seventy-per-cent criterion."""
    nights = _num(inputs, "nights_used", minimum=1, maximum=365)
    over_four = _num(inputs, "nights_over_4_hours", minimum=0, maximum=365)
    average_hours = _num(inputs, "average_hours_per_night", minimum=0, maximum=24)
    ahi = _num(inputs, "ahi", minimum=0, maximum=200)

    if over_four > nights:
        raise MissingInput("nights_over_4_hours cannot be larger than nights_used")
    percentage = over_four / nights * 100
    adherent = percentage >= 70

    return {
        "score": _round(percentage, 1),
        "band": "adherent" if adherent else "not adherent",
        "detail": (
            f"The device was used on {int(over_four)} of {int(nights)} nights for at "
            f"least four hours ({_round(percentage, 1)} %), with a mean of "
            f"{_round(average_hours, 1)} hours per night and an AHI of "
            f"{_round(ahi, 1)} events/h. The criterion of four hours on seventy per "
            f"cent of nights is {'met' if adherent else 'not met'}."
        ),
        "components": [
            {"label": "Nights used", "points": None, "detail": f"{int(nights)}"},
            {
                "label": "Nights with at least four hours",
                "points": None,
                "detail": f"{int(over_four)}",
            },
            {
                "label": "Share of nights with at least four hours",
                "points": None,
                "detail": f"{_round(percentage, 1)} %",
            },
            {
                "label": "Mean use per night",
                "points": None,
                "detail": f"{_round(average_hours, 1)} h",
            },
            {"label": "AHI", "points": None, "detail": f"{_round(ahi, 1)} events/h"},
        ],
        "notes": [
            "The criterion is the one the Medicare programme and the AASM use for the "
            "coverage of positive airway pressure therapy: at least four hours of use "
            "on at least seventy per cent of the nights.",
            "The AHI on the downloaded data is the residual index under therapy. A "
            "high residual index on an adherent patient points at the mask, the "
            "leak or the pressure, not at the adherence.",
            "The number of nights in the denominator has to be the nights the patient "
            "should have used the device, not the nights the device recorded.",
        ],
        "extra": {
            "score_display": f"{_round(percentage, 1)} % of nights",
            "score_unit": "%",
        },
    }


TOOLS = {
    "acid_base_solver": acid_base_solver,
    "smoking_history": smoking_history,
    "cockcroft_gault": cockcroft_gault,
    "ckd_epi_2021": ckd_epi_2021,
    "volume_doubling_time": volume_doubling_time,
    "ct_cardiac_ratios": ct_cardiac_ratios,
    "lus_bline_score": lus_bline_score,
    "mdr_classification": mdr_classification,
    "cpap_adherence": cpap_adherence,
}
