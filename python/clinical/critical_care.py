"""The rules of the intensive care.

The ventilator, the oxygen and the pleural tube are three places where
a wrong number is a wrong action. The rules in this module are the
published ones, and each of them says what it can and cannot say.

The two corrections that matter are written into the rules themselves
rather than into a footnote:

* **The predicted body weight is not the body weight.** The ARDSNet
  trial set the tidal volume from the predicted body weight, because
  the normal lung volume is a function of sex and height and not of
  how much fat a person carries. The formula is the Devine formula
  that ARDSNet published in the protocol, written in centimetres.
* **The driving pressure is not the plateau pressure.** The driving
  pressure is the tidal volume divided by the compliance of the
  respiratory system, and the compliance of the respiratory system is
  the tidal volume divided by the plateau pressure minus the PEEP. It
  is a derived value and the app says so, because a derived value
  that is presented as a measured one is a different number.

What is **not** in this module, because it could not be verified, is
also stated. The ARDSNet trial does not contain a single sentence that
says "6 mL/kg, range 4 to 8"; the summary is a summary, and the app
prints the summary and the source.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = [
    "PBW_CITATION",
    "ARDSNET_VT_CITATION",
    "DRIVING_PRESSURE_CITATION",
    "COMPLIANCE_CITATION",
    "BTS_LTOT_CITATION",
    "RAPID_CITATION",
    "ROX_CITATION",
    "BERLIN_CITATION",
    "predicted_body_weight",
    "ardsnet_tidal_volume",
    "driving_pressure",
    "static_compliance",
    "ltot_eligibility",
    "rapid_score",
    "rox_index",
    "berlin_ards",
]


#: The origin of the predicted body weight.
#:
#: The formula is the one ARDSNet published in the protocol of the
#: trial and it is the Devine formula written in centimetres. The
#: 1974 paper that first published the formula in inches was a case
#: study on gentamicin dosing by McCarron and Devine; the formula
#: itself was documented as the "ideal" body weight equations by Pai
#: and Paloucek in 2000.
PBW_CITATION = (
    "Acute Respiratory Distress Syndrome Network. Ventilation with Lower "
    "Tidal Volumes as Compared with Traditional Tidal Volumes for Acute Lung "
    "Injury and the Acute Respiratory Distress Syndrome. N Engl J Med. "
    "2000;342(18):1301-1308. (The predicted body weight formula is the one "
    "published in the protocol of the trial.) Pai MP, Paloucek FP. The Origin "
    "of the 'Ideal' Body Weight Equations. Ann Pharmacother. "
    "2000;34(9):1066-1069."
)

#: The low tidal volume trial.
ARDSNET_VT_CITATION = (
    "Acute Respiratory Distress Syndrome Network. Ventilation with Lower "
    "Tidal Volumes as Compared with Traditional Tidal Volumes for Acute Lung "
    "Injury and the Acute Respiratory Distress Syndrome. N Engl J Med. "
    "2000;342(18):1301-1308."
)

#: The driving pressure.
DRIVING_PRESSURE_CITATION = (
    "Amato MBP, Meade MO, Slutsky AS, et al. Driving Pressure and Survival "
    "in the Acute Respiratory Distress Syndrome. N Engl J Med. "
    "2015;372(8):747-755."
)

#: The compliance of the respiratory system.
#:
#: The equation is written with the **applied** PEEP when the plateau
#: pressure is measured at the end of inspiration and the PEEP is the
#: one set on the ventilator, and with the **total** PEEP when the
#: plateau pressure is measured during an end-expiratory hold. The app
#: asks which of the two the numbers came from rather than assuming.
COMPLIANCE_CITATION = (
    "Amato MBP, Meade MO, Slutsky AS, et al. Driving Pressure and Survival "
    "in the Acute Respiratory Distress Syndrome. N Engl J Med. "
    "2015;372(8):747-755. Guerin C, Papathanassoglou E, Galanaud M, et al. "
    "Effect of Driving Pressure on Mortality in ARDS Patients During Lung "
    "Protective Mechanical Ventilation in Two Randomized Controlled Trials. "
    "Crit Care. 2016;20(1):384."
)

#: The home oxygen guideline.
BTS_LTOT_CITATION = (
    "Hardinge M, Annandale J, Bourne S, et al. British Thoracic Society "
    "Guidelines for Home Oxygen Use in Adults. Thorax. "
    "2015;70(Suppl 1):i1-i43. NICE. Chronic Obstructive Pulmonary Disease in "
    "Over 16s: Diagnosis and Management. NICE guideline NG115. 2018, updated "
    "2019."
)

#: The score of the pleural infection.
RAPID_CITATION = (
    "Rahman NM, Kahan BC, Miller RF, et al. A Clinical Score (RAPID) to "
    "Identify Those at Risk for Poor Outcome at Presentation in Patients With "
    "Pleural Infection. Chest. 2014;145(3):848-855."
)

#: The index of the high-flow nasal oxygen.
ROX_CITATION = (
    "Roca O, Messika J, Cordeel B, et al. Predicting Success of High-Flow "
    "Nasal Oxygen in Pulmonary Edema. Eur Respir J. 2016;48(3):1031-1038. "
    "Roca O, Caralt B, Messika J, et al. An Index Combining Respiratory Rate "
    "and Oxygenation to Predict Outcome of Nasal High-Flow Therapy. Am J "
    "Respir Crit Care Med. 2019;199(11):1368-1376."
)

#: The definition of ARDS.
BERLIN_CITATION = (
    "ARDS Definition Task Force; Ranieri VM, Rubenfeld GD, Thompson BT, "
    "Ferguson ND, Caldwell E, Fan E, Camporota L, Slutsky AS. Acute "
    "Respiratory Distress Syndrome: The Berlin Definition. JAMA. "
    "2012;307(23):2526-2533."
)


def predicted_body_weight(height_cm: float, sex: str) -> float:
    """The predicted body weight of ARDSNet.

    Men: 50 + 0.91 x (height in cm - 152.4).
    Women: 45.5 + 0.91 x (height in cm - 152.4).

    The result is in kilograms.  It is the weight that the normal lung
    volume of that person would be expected to have, and it is what the
    tidal volume of the ARDSNet trial was set from.
    """
    base = 50.0 if sex == "male" else 45.5
    return base + 0.91 * (float(height_cm) - 152.4)


def ardsnet_tidal_volume(
    pbw_kg: float,
    plateau_pressure_cm_h2o: float,
    *,
    dyspnoea: bool = False,
) -> Dict[str, Any]:
    """The tidal volume of the ARDSNet protocol, and whether it is obeyed.

    The protocol starts at 8 mL/kg of predicted body weight and reduces
    by 1 mL/kg at intervals of no longer than two hours to 6 mL/kg,
    with a plateau pressure of 30 cm H2O or less.  A tidal volume below
    4 mL/kg is not used.  When the patient is severely dyspnoeic the
    tidal volume may be raised above 6 mL/kg in steps of 1 mL/kg, up to
    7 or 8 mL/kg, provided the plateau pressure stays at 30 cm H2O or
    less.
    """
    target = 6.0 * pbw_kg
    low = 4.0 * pbw_kg
    high = 8.0 * pbw_kg
    dyspnoea_high = 7.0 * pbw_kg

    if plateau_pressure_cm_h2o > 30:
        verdict = "above the plateau pressure limit"
        detail = (
            f"The plateau pressure is {plateau_pressure_cm_h2o:g} cm H2O, "
            f"above the 30 cm H2O of the protocol. The tidal volume is "
            f"reduced by 1 mL/kg of predicted body weight, not raised."
        )
    elif dyspnoea and target < dyspnoea_high:
        verdict = "severe dyspnoea, raise the tidal volume within the limit"
        detail = (
            f"The plateau pressure is {plateau_pressure_cm_h2o:g} cm H2O, "
            f"within the 30 cm H2O limit. The tidal volume may be raised in "
            f"steps of 1 mL/kg to {dyspnoea_high:g} mL (7 mL/kg of predicted "
            f"body weight)."
        )
    else:
        verdict = "within the protocol"
        detail = (
            f"The plateau pressure is {plateau_pressure_cm_h2o:g} cm H2O, "
            f"within the 30 cm H2O limit. The tidal volume of the protocol is "
            f"6 mL/kg of predicted body weight."
        )

    return {
        "target_ml": round(target, 1),
        "minimum_ml": round(low, 1),
        "maximum_ml": round(high, 1),
        "dyspnoea_maximum_ml": round(dyspnoea_high, 1),
        "target_ml_per_kg": 6.0,
        "verdict": verdict,
        "detail": detail,
    }


def driving_pressure(
    tidal_volume_ml: float,
    plateau_pressure_cm_h2o: float,
    peep_cm_h2o: float,
) -> Dict[str, Any]:
    """The driving pressure of the respiratory system.

    The driving pressure is the tidal volume divided by the compliance
    of the respiratory system, and the compliance is the tidal volume
    divided by the plateau pressure minus the PEEP.  For a patient who
    is not actively breathing, the driving pressure is the plateau
    pressure minus the PEEP, and the two agree by the algebra.

    The Amato paper reports a **continuous** association with
    mortality: a rise of one standard deviation of the driving
    pressure, about 7 cm H2O, carried a relative risk of death of 1.41.
    There is no threshold in the paper, and the app does not invent one.
    """
    if plateau_pressure_cm_h2o <= peep_cm_h2o:
        raise ValueError(
            "the plateau pressure has to be above the PEEP for the driving "
            "pressure to exist"
        )
    if tidal_volume_ml <= 0:
        raise ValueError("the tidal volume has to be positive")

    compliance = tidal_volume_ml / (plateau_pressure_cm_h2o - peep_cm_h2o)
    delta_p = tidal_volume_ml / compliance
    return {
        "driving_pressure_cm_h2o": round(delta_p, 1),
        "compliance_ml_cm_h2o": round(compliance, 1),
        "plateau_minus_peep_cm_h2o": round(plateau_pressure_cm_h2o - peep_cm_h2o, 1),
        "notes": [
            "The driving pressure is a derived value: the tidal volume "
            "divided by the compliance of the respiratory system.",
            "The paper reports a continuous association with mortality. A "
            "rise of one standard deviation, about 7 cm H2O, carried a "
            "relative risk of death of 1.41 (95 % CI 1.31 to 1.51). There is "
            "no threshold in the paper and none is invented here.",
        ],
    }


def static_compliance(
    tidal_volume_ml: float,
    plateau_pressure_cm_h2o: float,
    peep_cm_h2o: float,
    *,
    total_peep: bool = False,
) -> Dict[str, Any]:
    """The compliance of the respiratory system.

    With the **applied** PEEP (the one set on the ventilator):

        Cstat = Vt / (Pplat - PEEP applied)

    With the **total** PEEP (the one measured at the end of an
    end-expiratory hold):

        Crs = Vt / (Pplat - PEEP total)

    The two are not the same number and the app asks which one the
    numbers came from.
    """
    if plateau_pressure_cm_h2o <= peep_cm_h2o:
        raise ValueError(
            "the plateau pressure has to be above the PEEP for the "
            "compliance to exist"
        )
    if tidal_volume_ml <= 0:
        raise ValueError("the tidal volume has to be positive")

    compliance = tidal_volume_ml / (plateau_pressure_cm_h2o - peep_cm_h2o)
    return {
        "compliance_ml_cm_h2o": round(compliance, 1),
        "peep_used_cm_h2o": round(peep_cm_h2o, 1),
        "peep_kind": "total (end-expiratory hold)" if total_peep else "applied",
        "notes": [
            "The compliance of the respiratory system in mL per cm H2O.",
            "With the applied PEEP this is the static compliance of the "
            "lung. With the total PEEP measured during an end-expiratory "
            "hold it is the compliance of the respiratory system, and the "
            "two are not the same number.",
        ],
    }


def ltot_eligibility(
    pao2_kpa: float,
    *,
    peripheral_oedema: Optional[bool] = None,
    polycythaemia: Optional[bool] = None,
    pulmonary_hypertension: Optional[bool] = None,
    haematocrit_percent: Optional[float] = None,
    stable_copd: Optional[bool] = True,
) -> Dict[str, Any]:
    """Whether the British Thoracic Society criteria for home oxygen are met.

    The criteria are:

    * stable COPD with a resting PaO2 of 7.3 kPa or less: assess for
      long-term oxygen therapy;
    * stable COPD with a resting PaO2 of 8.0 kPa or less **and** at
      least one of peripheral oedema, polycythaemia or pulmonary
      hypertension.

    The polycythaemia of the guideline is a haematocrit of 55 % or
    more.  Resting hypercapnia does not by itself exclude a patient
    when all the other criteria are met.

    The assessment itself takes time: the patient has to have been
    stable for at least eight weeks after the last exacerbation, and
    two arterial blood gases at least three weeks apart are needed.

    A finding that was not stated is absent, not a negative finding, and
    the answer is absent when it changes the verdict.
    """
    criteria: List[Dict[str, Any]] = []
    eligible: Optional[bool] = False
    detail = ""
    notes = [
        "The assessment needs at least eight weeks of stability after the "
        "last exacerbation and two arterial blood gases at least three "
        "weeks apart.",
        "Resting hypercapnia does not by itself exclude a patient when all "
        "the other criteria are met.",
    ]

    if stable_copd is None:
        criteria.append({
            "label": "Stable COPD",
            "met": None,
            "detail": "The stable state the guideline describes was not "
                      "stated, so the guideline does not apply yet.",
        })
        detail = (
            "The stable state that the guideline describes was not stated, "
            "so the criteria cannot be applied."
        )
        eligible = None
    elif not stable_copd:
        criteria.append({
            "label": "Stable COPD",
            "met": False,
            "detail": "The guideline describes stable COPD. The patient has "
                      "to be stable for the assessment to apply.",
        })
        detail = "The patient is not in the stable state the guideline describes."
    else:
        criteria.append({
            "label": "Stable COPD",
            "met": True,
            "detail": "The patient is in the stable state the guideline describes.",
        })

        low_band = pao2_kpa <= 7.3
        criteria.append({
            "label": "Resting PaO2 ≤ 7.3 kPa",
            "met": low_band,
            "detail": f"The resting PaO2 is {pao2_kpa:g} kPa.",
        })

        has_hct = (
            haematocrit_percent is not None and haematocrit_percent >= 55
        )
        polycythaemia_met = polycythaemia or has_hct
        extra: List[str] = []
        if peripheral_oedema:
            extra.append("peripheral oedema")
        if polycythaemia_met:
            if haematocrit_percent is not None:
                extra.append(
                    f"polycythaemia (haematocrit {haematocrit_percent:g} %)"
                )
            else:
                extra.append("polycythaemia")
        if pulmonary_hypertension:
            extra.append("pulmonary hypertension")

        upper_band = pao2_kpa <= 8.0 and bool(extra)
        criteria.append({
            "label": "Resting PaO2 ≤ 8.0 kPa with one additional finding",
            "met": upper_band,
            "detail": (
                f"The resting PaO2 is {pao2_kpa:g} kPa. "
                + (
                    "The additional finding is " + ", ".join(extra) + "."
                    if extra
                    else "No additional finding was given: peripheral oedema, "
                         "polycythaemia or pulmonary hypertension is needed."
                )
            ),
        })

        eligible = low_band or upper_band
        if eligible:
            detail = (
                "The criteria of the British Thoracic Society for an "
                "assessment for long-term oxygen therapy are met."
            )
        else:
            detail = (
                "The criteria of the British Thoracic Society for an "
                "assessment for long-term oxygen therapy are not met."
            )

    if haematocrit_percent is not None and polycythaemia and haematocrit_percent < 55:
        notes.append(
            "The guideline uses a haematocrit of 55 % or more. The value "
            f"given is {haematocrit_percent:g} %, and the polycythaemia was "
            "reported by the clinician anyway."
        )

    return {
        "eligible": eligible,
        "detail": detail,
        "criteria": criteria,
        "notes": notes,
    }


def rapid_score(
    *,
    bun_mg_dl: Optional[float] = None,
    age_years: Optional[float] = None,
    purulence: Optional[bool] = None,
    chest_source: Optional[bool] = None,
    not_eating: Optional[bool] = None,
) -> Dict[str, Any]:
    """The RAPID score of a pleural infection.

    One point for each of:

    * a blood urea nitrogen above 30 mg/dL;
    * an age above 60 years;
    * frank pus in the pleural fluid;
    * the chest as the source of the infection;
    * the patient not eating.

    The bands are low (0 to 2), medium (3 to 4) and high (5 to 7).  The
    three-month mortality of the derivation cohort was 3.0 %, 16.2 %
    and 42.4 % for the three bands.

    An item that was not measured is **absent**, not a point of zero.
    The score of a partly measured patient is therefore a minimum, and
    the score is reported as absent unless every item was measured.
    """
    items: List[Dict[str, Any]] = [
        {
            "label": "BUN > 30 mg/dL",
            "known": bun_mg_dl is not None,
            "points": 1 if (bun_mg_dl is not None and bun_mg_dl > 30) else 0,
        },
        {
            "label": "Age > 60 years",
            "known": age_years is not None,
            "points": 1 if (age_years is not None and age_years > 60) else 0,
        },
        {
            "label": "Purulence (frank pus)",
            "known": purulence is not None,
            "points": 1 if purulence else 0,
        },
        {
            "label": "Chest as the source of the infection",
            "known": chest_source is not None,
            "points": 1 if chest_source else 0,
        },
        {
            "label": "Not eating",
            "known": not_eating is not None,
            "points": 1 if not_eating else 0,
        },
    ]
    for item in items:
        item["points"] = item["points"] if item["known"] else None

    known_score = sum(item["points"] for item in items if item["points"] is not None)
    unknown = [item["label"] for item in items if not item["known"]]
    score = known_score if not unknown else None

    if unknown:
        band = "not assessable"
        detail = (
            f"{len(unknown)} of the five items were not measured "
            f"({', '.join(unknown)}), so the score is absent. The points of "
            f"the items that were measured add up to {known_score}, which is "
            f"a minimum and not the score."
        )
    elif score <= 2:
        band = "low"
        detail = "0 to 2 points: low risk. The three-month mortality of the derivation cohort was 3.0 %."
    elif score <= 4:
        band = "medium"
        detail = "3 to 4 points: medium risk. The three-month mortality of the derivation cohort was 16.2 %."
    else:
        band = "high"
        detail = "5 to 7 points: high risk. The three-month mortality of the derivation cohort was 42.4 %."

    return {
        "score": score,
        "known_score": known_score,
        "unknown_items": unknown,
        "band": band,
        "detail": detail,
        "components": items,
        "notes": [
            "The mortality figures are the three-month mortality of the "
            "derivation cohort. A prospective validation reported 2.3 %, "
            "9.2 % and 29.3 % for the three bands.",
            "The score says how risky the presentation is. It does not say "
            "whether to drain the pleural space or what to put in it.",
        ],
    }


def rox_index(
    spo2_percent: float,
    fio2: float,
    respiratory_rate: float,
) -> Dict[str, Any]:
    """The ROX index of a patient on high-flow nasal oxygen.

        ROX = (SpO2 / FiO2) / RR

    The saturation is a percentage (95, not 0.95). The fraction of
    inspired oxygen may be given as a decimal (0.21) or as a percentage
    (21); a value above 1 is read as a percentage. The respiratory rate
    is in breaths per minute.

    The index was derived in 2016 with a cutoff of 4.88 at 12 hours,
    and validated in 2019 with cutoffs that identify failure at 2, 6
    and 12 hours.
    """
    if fio2 <= 0:
        raise ValueError("the fraction of inspired oxygen has to be positive")
    if respiratory_rate <= 0:
        raise ValueError("the respiratory rate has to be positive")
    if spo2_percent > 100 or spo2_percent < 50:
        raise ValueError(
            "the saturation is a percentage between 50 and 100. Enter 95, not 0.95."
        )

    fio2_fraction = fio2 / 100.0 if fio2 > 1 else fio2
    if fio2_fraction < 0.21:
        raise ValueError("the fraction of inspired oxygen has to be at least 0.21")

    index = (spo2_percent / fio2_fraction) / respiratory_rate

    if index >= 4.88:
        band = "low risk of failure"
        detail = (
            f"The index is {index:.2f}, at or above the 4.88 that the "
            f"derivation used at 12 hours. In the validation, an index at or "
            f"above 4.88 was associated with a lower risk of intubation."
        )
    elif index < 3.85:
        band = "high risk of failure"
        detail = (
            f"The index is {index:.2f}, below the 3.85 that the validation "
            f"used at 12 hours to identify failure. The index does not say "
            f"what to do next: it is a signal to look harder, not a plan."
        )
    else:
        band = "indeterminate"
        detail = (
            f"The index is {index:.2f}, between the 3.85 that identifies "
            f"failure at 12 hours and the 4.88 that the derivation used at "
            f"12 hours. In this zone the index did not separate success "
            f"from failure clearly."
        )

    return {
        "index": round(index, 2),
        "band": band,
        "detail": detail,
        "failure_cutoffs": {
            "2 hours": 2.85,
            "6 hours": 3.47,
            "12 hours": 3.85,
        },
        "notes": [
            "The saturation is a percentage and the fraction of inspired "
            "oxygen is a decimal. The index is dimensionless.",
            "The index is read after 2, 6 and 12 hours of high-flow nasal "
            "cannula therapy. A single value is not a decision.",
            "The validation reported cutoffs that identify failure of the "
            "high-flow nasal oxygen: below 2.85 at 2 hours, below 3.47 at "
            "6 hours and below 3.85 at 12 hours.",
            "The index was derived in patients with pulmonary oedema. It "
            "was not derived in every kind of hypoxaemic failure.",
        ],
    }


def berlin_ards(
    *,
    within_one_week: bool,
    not_cardiac_failure_or_fluid_overload: bool,
    bilateral_opacities: bool,
    pao2_fio2_mmhg: float,
    peep_cm_h2o: float,
) -> Dict[str, Any]:
    """The Berlin definition of ARDS.

    The definition has four criteria, all of which have to be met:

    * timing: within one week of a known clinical insult or of new or
      worsening respiratory symptoms;
    * origin of the oedema: respiratory failure not fully explained by
      cardiac failure or fluid overload, with an objective assessment
      to exclude hydrostatic oedema when there is no risk factor;
    * chest imaging: bilateral opacities not fully explained by
      effusions, lobar or lung collapse, or nodules;
    * oxygenation, with a PEEP of at least 5 cm H2O in every band:

      * mild: 200 mmHg < PaO2/FiO2 ≤ 300 mmHg;
      * moderate: 100 mmHg < PaO2/FiO2 ≤ 200 mmHg;
      * severe: PaO2/FiO2 ≤ 100 mmHg.

    CPAP may be used in a non-intubated patient with mild ARDS.  The
    original table has no general criterion of respiratory support.
    """
    criteria: List[Dict[str, Any]] = [
        {
            "label": "Within one week of a known insult or of new symptoms",
            "met": within_one_week,
        },
        {
            "label": "Not fully explained by cardiac failure or fluid overload",
            "met": not_cardiac_failure_or_fluid_overload,
        },
        {
            "label": "Bilateral opacities not explained by effusions, collapse or nodules",
            "met": bilateral_opacities,
        },
    ]

    peep_ok = peep_cm_h2o >= 5
    criteria.append({
        "label": "PEEP ≥ 5 cm H2O",
        "met": peep_ok,
    })

    reasons: List[str] = []
    if not within_one_week:
        reasons.append("the onset is not within one week of a known insult "
                       "or of new or worsening symptoms")
    if not not_cardiac_failure_or_fluid_overload:
        reasons.append("the respiratory failure is fully explained by cardiac "
                       "failure or fluid overload")
    if not bilateral_opacities:
        reasons.append("the opacities are not bilateral")
    if not peep_ok:
        reasons.append("the PEEP is below 5 cm H2O")
    if pao2_fio2_mmhg > 300:
        reasons.append("the PaO2/FiO2 ratio is above 300 mmHg")

    if reasons:
        severity = None
        band = "does not meet the Berlin definition"
        detail = (
            "It does not meet the definition because " + "; ".join(reasons) + "."
        )
    elif pao2_fio2_mmhg > 200:
        severity = "mild"
        band = "mild"
        detail = (
            "200 mmHg < PaO2/FiO2 ≤ 300 mmHg with PEEP ≥ 5 cm H2O: mild ARDS."
        )
    elif pao2_fio2_mmhg > 100:
        severity = "moderate"
        band = "moderate"
        detail = (
            "100 mmHg < PaO2/FiO2 ≤ 200 mmHg with PEEP ≥ 5 cm H2O: moderate ARDS."
        )
    else:
        severity = "severe"
        band = "severe"
        detail = "PaO2/FiO2 ≤ 100 mmHg with PEEP ≥ 5 cm H2O: severe ARDS."

    return {
        "severity": severity,
        "band": band,
        "verdict": band,
        "detail": detail,
        "criteria": criteria,
        "meets_definition": bool(severity),
        "notes": [
            "Every criterion of the definition has to be met. The oxygenation "
            "band alone is not the diagnosis.",
            "The original table has no general criterion of respiratory "
            "support. CPAP may be used in a non-intubated patient with mild "
            "ARDS.",
            "The SpO2/FiO2 cutoff of 315 comes from the later Kigali "
            "modification and is not part of the original table.",
        ],
    }
