"""The reference values of the lung function tests, and the two rules that read them.

The equations of the **Global Lung Function Initiative** are not one
set of equations but a family, and the family grew:

* the **GLI-2012** equations of the spirometry, of Quanjer et al.
  (Eur Respir J 2012;40(6):1324-1343), are in
  ``clinical.pft_reference`` and are still the ones the app uses by
  default;
* the **GLI-2017** equations of the carbon monoxide transfer factor,
  of Stanojevic et al. (Eur Respir J 2017;50(3):1700010, with the
  correction of Eur Respir J 2020;56(4):1750010), are here;
* the **GLI-2021** equations of the static lung volumes, of Hall et
  al. (Eur Respir J 2021;57(3):2000289), are here;
* the **GLI global (2022)** equations of the spirometry, of Bowerman
  et al. (Am J Respir Crit Care Med 2023;207(6):768-774), are here.
  They are an **alternative** race-neutral set for the FEV1, the FVC
  and the ratio.  They do not formally replace the GLI-2012 equations,
  and the app says so;
* the **Hankinson 1999** equations of the peak flow and of the
  FEF25-75, of Hankinson et al. (Am J Respir Crit Care Med
  1999;159(1):179-187), are here, because the GLI-2012 tables do not
  carry the peak flow.

What the haemoglobin does to the DLCO
-------------------------------------

The **ATS/ERS 2017** measurement standard (Graham et al., Eur Respir J
2017;49(1):1600016) says that the **predicted** value is adjusted for
the haemoglobin of the patient, and not the measured value:

* for an adult male and for an adolescent male, and for an adult
  female and for a child under 15 years::

    predicted (adjusted) = predicted x (1.7 x Hb) / (10.22 + Hb)
    predicted (adjusted) = predicted x (1.7 x Hb) / (9.38 + Hb)

The **GLI-2017** standard, on the other hand, states that the TLCO
values are **not** corrected for the haemoglobin and that the
haemoglobin has to be considered in the interpretation.  Both are
printed here: the uncorrected predicted value, and the adjusted one
when the haemoglobin is known.  When it is not known, the app says
that it is not known and does not substitute the population value,
because that value is not in the sources this module can verify.

The bronchodilator response
----------------------------

The **ERS/ATS 2022** interpretive standard (Stanojevic et al., Eur
Respir J 2022;60(1):2101499) recommends a change of **more than 10 %
of the predicted value** in the FEV1 **or** the FVC, computed as::

    (post - pre) x 100 / predicted

The older rule of 200 mL and 12 % of the baseline is not recommended
any more, and the app does not apply it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .pft_tables import (
    TableError,
    bowerman_2022_table,
    gli_2017_table,
    gli_2021_table,
    hankinson_1999_rows,
)

__all__ = [
    "GLI_2017_CITATION",
    "GLI_2021_CITATION",
    "GLI_GLOBAL_2022_CITATION",
    "HANKINSON_1999_CITATION",
    "ATS_ERS_DLCO_CITATION",
    "BDR_CITATION",
    "GOLD_2025_CITATION",
    "ReferenceError_",
    "dlco_reference",
    "lung_volume_reference",
    "race_neutral_spirometry",
    "flow_reference",
    "bronchodilator_response",
    "gold_grade",
]


#: The reference values of the carbon monoxide transfer factor.
GLI_2017_CITATION = (
    "Stanojevic S, Graham BL, Cooper BG, et al.; GLI TLCO working group. "
    "Official ERS technical standards: Global Lung Function Initiative "
    "reference values for the carbon monoxide transfer factor for Caucasians. "
    "Eur Respir J. 2017;50(3):1700010. (Correction: Eur Respir J. "
    "2020;56(4):1750010.)"
)

#: The reference values of the static lung volumes.
GLI_2021_CITATION = (
    "Hall GL, Filipow N, Ruppel G, et al.; GLI Network members. Official ERS "
    "technical standard: Global Lung Function Initiative reference values for "
    "static lung volumes in individuals of European ancestry. Eur Respir J. "
    "2021;57(3):2000289."
)

#: The race-neutral reference values of the spirometry.
GLI_GLOBAL_2022_CITATION = (
    "Bowerman C, Bhakta NR, Brazzale D, et al. A Race-neutral Approach to the "
    "Interpretation of Lung Function Measurements. Am J Respir Crit Care Med. "
    "2023;207(6):768-774. (The equations are called GLI global (2022).)"
)

#: The reference values of the peak flow and of the FEF25-75.
HANKINSON_1999_CITATION = (
    "Hankinson JL, Odencrantz JR, Fedan KB. Spirometric reference values from "
    "a sample of the general U.S. population. Am J Respir Crit Care Med. "
    "1999;159(1):179-187."
)

#: The measurement standard of the diffusion capacity.
ATS_ERS_DLCO_CITATION = (
    "Graham BL, Albert S, Biringer T, et al. 2016 Updated Standardization of "
    "Carbon Monoxide Uptake in the Lung: Recommendations of the ERS and the "
    "ATS. Eur Respir J. 2017;49(1):1600016."
)

#: The interpretive standard of the bronchodilator response.
BDR_CITATION = (
    "Stanojevic S, Graham BL, Pesich MF, et al. ERS/ATS technical standard on "
    "interpretive strategies for routine lung function tests. Eur Respir J. "
    "2022;60(1):2101499."
)

#: The grading of the airflow limitation.
GOLD_2025_CITATION = (
    "Global Initiative for Chronic Lung Disease (GOLD). Global Strategy for "
    "the Diagnosis, Management, and Prevention of COPD. 2025 report. Figure "
    "2.8 and the Pocket Guide v1.2 of 13 December 2024."
)


class ReferenceError_(ValueError):
    """Raised when a reference value cannot be computed.

    The name carries a trailing underscore so that it does not shadow
    the built-in ``ReferenceError``.
    """


#: The z-score of the lower limit of normal: the fifth percentile.
_Z_LOW = -1.6448536269514722

#: The z-score of the upper limit of normal: the ninety-fifth
#: percentile.
_Z_HIGH = 1.6448536269514722

#: The unit of the transfer factor in SI units, and the factor that
#: turns it into the traditional unit of mL per minute per mmHg. It is
#: the molar volume of a gas at 22.4 L per mole and the definition of
#: the millimetre of mercury.
_TLCO_SI_TO_TRADITIONAL = 22.4 / 7.500616827041698

#: The parameters of the GLI-2017 table and the unit of each of them.
_GLI_2017_PARAMETERS = {
    "TLCO": "mmol/min/kPa",
    "DLCO": "mL/min/mmHg",
    "KCO_SI": "mmol/min/kPa/L",
    "KCO_trad": "mL/min/mmHg/L",
    "VA": "L",
}

#: The parameters of the GLI-2021 table and the unit of each of them.
_GLI_2021_PARAMETERS = {
    "FRC": "L",
    "TLC": "L",
    "RV": "L",
    "RV_TLC": "%",
    "ERV": "L",
    "IC": "L",
    "VC": "L",
}

#: The parameters of the GLI global (2022) table and the unit of each.
_GLI_GLOBAL_PARAMETERS = {
    "FEV1": "L",
    "FVC": "L",
    "FEV1FVC": "ratio",
}

#: The sexes the tables know.
_SEXES = ("male", "female")


def _sex(sex: str) -> str:
    text = str(sex or "").strip().lower()
    if text in ("male", "m", "man", "1"):
        return "male"
    if text in ("female", "f", "woman", "2"):
        return "female"
    raise ReferenceError_(f"the sex {sex!r} is not one the equations know")


def _standardise(value: float, l: float, m: float, s: float, z: float) -> float:
    """The measurement at a given z-score."""
    return m * ((1 + z * l * s) ** (1.0 / l))


def _entry(
    name: str,
    unit: str,
    measured: Optional[float],
    l: float,
    m: float,
    s: float,
) -> Dict[str, Any]:
    """The reference values of one parameter."""
    lower = _standardise(1.0, l, m, s, _Z_LOW)
    upper = _standardise(1.0, l, m, s, _Z_HIGH)
    entry: Dict[str, Any] = {
        "parameter": name,
        "unit": unit,
        "predicted": m,
        "lower_limit_of_normal": lower,
        "upper_limit_of_normal": upper,
    }
    if measured is not None:
        value = float(measured)
        z = (((value / m) ** l) - 1) / (l * s)
        entry["measured"] = value
        entry["z_score"] = z
        entry["percent_predicted"] = value / m * 100.0
        entry["below_lower_limit_of_normal"] = z < _Z_LOW
        entry["above_upper_limit_of_normal"] = z > _Z_HIGH
    return entry


def _check_age_height(age_years: float, height_cm: float) -> Tuple[float, float]:
    age = float(age_years)
    height = float(height_cm)
    if age != age or height != height:
        raise ReferenceError_("the age and the height have to be numbers")
    if age <= 0:
        raise ReferenceError_("the age has to be positive")
    if height <= 0:
        raise ReferenceError_("the height has to be positive")
    return age, height


# ---------------------------------------------------------------------------
# The diffusion capacity
# ---------------------------------------------------------------------------


def dlco_reference(
    age_years: float,
    sex: str,
    height_cm: float,
    *,
    dlco_measured: Optional[float] = None,
    haemoglobin_g_dl: Optional[float] = None,
) -> Dict[str, Any]:
    """The reference values of the carbon monoxide transfer factor.

    The parameters are the TLCO in SI units, the DLCO and the KCO in
    the traditional units, and the alveolar volume.  A measured DLCO
    is optional; when it is given, the z-score and the percentage of
    the predicted value are reported with it.

    The haemoglobin is optional.  When it is given, the predicted DLCO
    is also given adjusted for it, the way the ATS/ERS 2017 standard
    asks.  When it is not given, the app says that it is not known: the
    population reference value of the standard is not in a source this
    module can verify, and a reference value that was invented would be
    worse than an absent one.
    """
    age, height = _check_age_height(age_years, height_cm)
    sex_code = _sex(sex)
    table = gli_2017_table()

    values: Dict[str, Any] = {}
    for name, unit in _GLI_2017_PARAMETERS.items():
        try:
            l, m, s = table.lms(name, sex_code, age, height)
        except TableError as exc:
            raise ReferenceError_(str(exc)) from exc
        measured = dlco_measured if name == "DLCO" else None
        values[name] = _entry(name, unit, measured, l, m, s)

    notes = [
        "The GLI-2017 values are for the Caucasian population and are not "
        "stratified by ethnicity.",
        "The GLI-2017 standard states that the TLCO values are not "
        "corrected for the haemoglobin and that the haemoglobin has to be "
        "considered in the interpretation.",
    ]

    adjusted: Optional[Dict[str, Any]] = None
    if haemoglobin_g_dl is not None:
        hb = float(haemoglobin_g_dl)
        if hb <= 0:
            raise ReferenceError_("the haemoglobin has to be positive")
        # Equation 31 of the standard for the males and equation 32 for
        # the females and for the children under 15 years.
        denominator = (
            9.38 if (sex_code == "female" or age < 15) else 10.22
        )
        factor = (1.7 * hb) / (denominator + hb)
        predicted = values["DLCO"]["predicted"]
        adjusted = {
            "predicted": predicted * factor,
            "factor": factor,
            "equation": (
                "Equation 32 (female, or under 15 years): "
                "predicted x (1.7 x Hb) / (9.38 + Hb)"
                if denominator == 9.38
                else "Equation 31 (male, or 15 years and over): "
                     "predicted x (1.7 x Hb) / (10.22 + Hb)"
            ),
        }
        notes.append(
            "The predicted DLCO above is the uncorrected value of the GLI. "
            "The predicted value adjusted for the haemoglobin of the patient "
            "is the one to compare the measurement with, by the ATS/ERS 2017 "
            "standard."
        )
    else:
        notes.append(
            "The haemoglobin of the patient was not given, so the predicted "
            "DLCO is not adjusted for it. The ATS/ERS 2017 standard asks for "
            "the predicted value to be adjusted for the haemoglobin of the "
            "patient before the measurement is compared with it."
        )

    return {
        "available": True,
        "equations": "GLI-2017",
        "citation": GLI_2017_CITATION,
        "measurement_standard": ATS_ERS_DLCO_CITATION,
        "age_years": age,
        "sex": sex_code,
        "height_cm": height,
        "values": values,
        "haemoglobin_adjusted": adjusted,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# The static lung volumes
# ---------------------------------------------------------------------------


def lung_volume_reference(
    age_years: float,
    sex: str,
    height_cm: float,
    *,
    measured: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """The reference values of the static lung volumes.

    The parameters are the functional residual capacity, the total lung
    capacity, the residual volume, the ratio of the residual volume to
    the total lung capacity, the expiratory reserve volume, the
    inspiratory capacity and the vital capacity.

    The ratio is modelled as a **percentage** (about 15 to 45), so a
    measured ratio is given as a percentage and not as a fraction.
    """
    age, height = _check_age_height(age_years, height_cm)
    sex_code = _sex(sex)
    table = gli_2021_table()
    measured = measured or {}

    values: Dict[str, Any] = {}
    for name, unit in _GLI_2021_PARAMETERS.items():
        try:
            l, m, s = table.lms(name, sex_code, age, height)
        except TableError as exc:
            raise ReferenceError_(str(exc)) from exc
        values[name] = _entry(name, unit, measured.get(name), l, m, s)

    return {
        "available": True,
        "equations": "GLI-2021",
        "citation": GLI_2021_CITATION,
        "age_years": age,
        "sex": sex_code,
        "height_cm": height,
        "values": values,
        "notes": [
            "The GLI-2021 values are for individuals of European ancestry and "
            "are not stratified by ethnicity.",
            "The ratio of the residual volume to the total lung capacity is "
            "modelled as a percentage, so a measured ratio is given as a "
            "percentage and not as a fraction.",
        ],
    }


# ---------------------------------------------------------------------------
# The race-neutral spirometry
# ---------------------------------------------------------------------------


def race_neutral_spirometry(
    age_years: float,
    sex: str,
    height_cm: float,
    *,
    measured: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """The reference values of the race-neutral equations of 2022.

    The equations of Bowerman et al. are an **alternative** set for the
    FEV1, the FVC and the ratio.  They do not formally replace the
    GLI-2012 equations, and the app does not say that they do: a
    clinician who wants the other set has both.

    The equations cover the age of 3 to 95 years.  They do not cover
    the FEF25-75, the FEV0.75, the peak flow or the lung volumes.
    """
    age, height = _check_age_height(age_years, height_cm)
    sex_code = _sex(sex)
    table = bowerman_2022_table()
    measured = measured or {}

    values: Dict[str, Any] = {}
    for name, unit in _GLI_GLOBAL_PARAMETERS.items():
        try:
            l, m, s = table.lms(name, sex_code, age, height)
        except TableError as exc:
            raise ReferenceError_(str(exc)) from exc
        values[name] = _entry(name, unit, measured.get(name), l, m, s)

    return {
        "available": True,
        "equations": "GLI global (2022)",
        "citation": GLI_GLOBAL_2022_CITATION,
        "age_years": age,
        "sex": sex_code,
        "height_cm": height,
        "values": values,
        "notes": [
            "These are the race-neutral equations of Bowerman et al. They are "
            "an alternative to the GLI-2012 equations and do not formally "
            "replace them.",
            "They cover the FEV1, the FVC and the ratio only. They do not "
            "cover the FEF25-75, the FEV0.75, the peak flow or the lung "
            "volumes.",
            "The ratio of the FEV1 to the FVC is a fraction, so it is given "
            "as a fraction and not as a percentage.",
        ],
    }


# ---------------------------------------------------------------------------
# The peak flow and the FEF25-75
# ---------------------------------------------------------------------------


#: The height ranges of the Hankinson 1999 tables, in centimetres, for
#: every sex, ethnicity and age group.
_HANKINSON_HEIGHTS = {
    ("male", "caucasian", "child"): (122.0, 192.0),
    ("male", "african_american", "child"): (122.0, 194.0),
    ("male", "mexican_american", "child"): (120.0, 180.0),
    ("male", "caucasian", "adult"): (158.0, 194.0),
    ("male", "african_american", "adult"): (158.0, 196.0),
    ("male", "mexican_american", "adult"): (156.0, 192.0),
    ("female", "caucasian", "child"): (118.0, 178.0),
    ("female", "african_american", "child"): (118.0, 184.0),
    ("female", "mexican_american", "child"): (114.0, 172.0),
    ("female", "caucasian", "adult"): (145.0, 180.0),
    ("female", "african_american", "adult"): (146.0, 180.0),
    ("female", "mexican_american", "adult"): (136.0, 172.0),
}

#: The ethnicity of the Hankinson 1999 tables.
_HANKINSON_ETHNICITIES = ("caucasian", "african_american", "mexican_american")


def _hankinson_ethnicity(ethnicity: str) -> str:
    text = str(ethnicity or "caucasian").strip().lower()
    if text in ("caucasian", "white", "european", ""):
        return "caucasian"
    if text in ("african_american", "african-american", "african american", "black"):
        return "african_american"
    if text in ("mexican_american", "mexican-american", "mexican american"):
        return "mexican_american"
    raise ReferenceError_(
        f"the ethnicity {ethnicity!r} is not one the tables of 1999 know"
    )


def _hankinson_age_group(sex_code: str, age: float) -> str:
    # A boy is a child up to 19 years and a girl up to 17 years, and
    # the paper has a separate equation for each.
    limit = 19 if sex_code == "male" else 17
    return "child" if age <= limit else "adult"


def flow_reference(
    age_years: float,
    sex: str,
    height_cm: float,
    *,
    ethnicity: str = "caucasian",
    measured: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """The reference values of the peak flow and of the FEF25-75.

    The tables of Hankinson et al. are of the general population of the
    United States and are stratified by sex, by ethnicity and by two
    age groups.  They are used here because the GLI-2012 tables carry
    neither the peak flow nor the FEF25-75.

    The tables are regression equations rather than LMS equations, so
    they give the predicted value and the lower limit of normal
    directly.  The upper limit is the mirror of the lower one around
    the predicted value, which is how the paper defines it.
    """
    age, height = _check_age_height(age_years, height_cm)
    sex_code = _sex(sex)
    ethnicity_code = _hankinson_ethnicity(ethnicity)
    measured = measured or {}

    if age < 8 or age > 80:
        raise ReferenceError_(
            f"the tables of 1999 cover the age of 8 to 80 years, not {age:g}"
        )
    age_group = _hankinson_age_group(sex_code, age)
    height_range = _HANKINSON_HEIGHTS[(sex_code, ethnicity_code, age_group)]
    if height < height_range[0] or height > height_range[1]:
        raise ReferenceError_(
            f"the height of {height:g} cm is outside the range of the table "
            f"({height_range[0]:g} to {height_range[1]:g} cm for a "
            f"{sex_code} {ethnicity_code} {age_group})"
        )

    rows = hankinson_1999_rows()
    values: Dict[str, Any] = {}
    for name, unit in (("PEF", "L/s"), ("FEF25_75", "L/s")):
        row = next(
            (
                item
                for item in rows
                if item["parameter"] == name
                and item["sex"] == sex_code
                and item["ethnicity"] == ethnicity_code
                and item["age_group"] == age_group
            ),
            None,
        )
        if row is None:
            raise ReferenceError_(
                f"the tables of 1999 have no row for {name}, {sex_code}, "
                f"{ethnicity_code}, {age_group}"
            )
        a0 = float(row["a0_pred"])
        a1 = float(row["a1_age"])
        a2 = float(row["a2_age2"])
        a3_pred = float(row["a3_ht2_pred"])
        a3_lln = float(row["a3_ht2_lln"])
        base = a0 + a1 * age + a2 * age * age
        predicted = base + a3_pred * height * height
        lower = base + a3_lln * height * height
        upper = 2.0 * predicted - lower
        standard_error = (predicted - lower) / 1.645

        entry: Dict[str, Any] = {
            "parameter": name,
            "unit": unit,
            "predicted": predicted,
            "lower_limit_of_normal": lower,
            "upper_limit_of_normal": upper,
        }
        value = measured.get(name)
        if value is not None:
            measured_value = float(value)
            entry["measured"] = measured_value
            entry["z_score"] = (measured_value - predicted) / standard_error
            entry["percent_predicted"] = measured_value / predicted * 100.0
            entry["below_lower_limit_of_normal"] = measured_value < lower
            entry["above_upper_limit_of_normal"] = measured_value > upper
        values[name] = entry

    return {
        "available": True,
        "equations": "Hankinson 1999",
        "citation": HANKINSON_1999_CITATION,
        "age_years": age,
        "sex": sex_code,
        "height_cm": height,
        "ethnicity": ethnicity_code,
        "age_group": age_group,
        "values": values,
        "notes": [
            "The tables of 1999 are of the general population of the United "
            "States. They are used here because the GLI-2012 tables carry "
            "neither the peak flow nor the FEF25-75.",
            "The upper limit of normal is the mirror of the lower limit "
            "around the predicted value, which is how the paper defines it.",
        ],
    }


# ---------------------------------------------------------------------------
# The bronchodilator response
# ---------------------------------------------------------------------------


def bronchodilator_response(
    *,
    pre_fev1_l: float,
    post_fev1_l: float,
    fev1_predicted_l: float,
    pre_fvc_l: Optional[float] = None,
    post_fvc_l: Optional[float] = None,
    fvc_predicted_l: Optional[float] = None,
) -> Dict[str, Any]:
    """The bronchodilator response, by the ERS/ATS 2022 standard.

    A response is positive when the change in the FEV1 **or** in the
    FVC is more than 10 % of the **predicted** value::

        (post - pre) x 100 / predicted

    The criterion of 200 mL and 12 % of the baseline is not
    recommended any more, and it is not applied here.  A value that
    was not measured is absent, and it is not a part of the criterion.
    """
    if fev1_predicted_l <= 0:
        raise ReferenceError_("the predicted FEV1 has to be positive")

    #: The tolerance of the comparison, in percentage points. A change
    #: that is mathematically exactly 10 % is 10.000000000000009 % when
    #: it is computed from two decimals, and a criterion must not turn
    #: on the last bit of a float.
    _TOLERANCE = 1e-9

    components: List[Dict[str, Any]] = []
    met = False

    change = post_fev1_l - pre_fev1_l
    percent = change * 100.0 / fev1_predicted_l
    positive = percent > 10.0 + _TOLERANCE
    met = met or positive
    components.append({
        "label": "FEV1",
        "change_l": change,
        "percent_of_predicted": percent,
        "criterion_met": positive,
        "detail": (
            f"The FEV1 went from {pre_fev1_l:g} L to {post_fev1_l:g} L: "
            f"{change:+.2f} L, which is {percent:+.1f} % of the predicted "
            f"{fev1_predicted_l:g} L. The criterion is more than 10 % of the "
            f"predicted value."
        ),
    })

    fvc_available = None not in (pre_fvc_l, post_fvc_l, fvc_predicted_l)
    if fvc_available:
        fvc_change = post_fvc_l - pre_fvc_l
        fvc_percent = fvc_change * 100.0 / fvc_predicted_l
        fvc_positive = fvc_percent > 10.0 + _TOLERANCE
        met = met or fvc_positive
        components.append({
            "label": "FVC",
            "change_l": fvc_change,
            "percent_of_predicted": fvc_percent,
            "criterion_met": fvc_positive,
            "detail": (
                f"The FVC went from {pre_fvc_l:g} L to {post_fvc_l:g} L: "
                f"{fvc_change:+.2f} L, which is {fvc_percent:+.1f} % of the "
                f"predicted {fvc_predicted_l:g} L. The criterion is more than "
                f"10 % of the predicted value."
            ),
        })
    else:
        components.append({
            "label": "FVC",
            "change_l": None,
            "percent_of_predicted": None,
            "criterion_met": None,
            "detail": "The FVC was not measured, so the criterion cannot be "
                      "applied to it.",
        })

    return {
        "band": "positive" if met else "negative",
        "criterion_met": met,
        "components": components,
        "notes": [
            "The criterion of the ERS/ATS standard of 2022 is a change of "
            "more than 10 % of the predicted value in the FEV1 or in the "
            "FVC. The older criterion of 200 mL and 12 % of the baseline is "
            "not recommended any more.",
            "The change of exactly 10 % of the predicted value does not meet "
            "the criterion: the standard says more than 10 %.",
        ],
    }


# ---------------------------------------------------------------------------
# The grade of the airflow limitation
# ---------------------------------------------------------------------------


def gold_grade(
    fev1_percent_predicted: float,
    fev1_fvc_ratio_percent: Optional[float] = None,
) -> Dict[str, Any]:
    """The grade of the airflow limitation of the GOLD report of 2025.

    The grade is read from the **post-bronchodilator** FEV1:

    * GOLD 1, at least 80 % of the predicted value;
    * GOLD 2, from 50 % to below 80 %;
    * GOLD 3, from 30 % to below 50 %;
    * GOLD 4, below 30 %.
    """
    value = float(fev1_percent_predicted)
    if value >= 80:
        grade = "GOLD 1"
        detail = "GOLD 1: mild airflow limitation (FEV1 at least 80 % of the predicted value)."
    elif value >= 50:
        grade = "GOLD 2"
        detail = "GOLD 2: moderate airflow limitation (FEV1 from 50 % to below 80 % of the predicted value)."
    elif value >= 30:
        grade = "GOLD 3"
        detail = "GOLD 3: severe airflow limitation (FEV1 from 30 % to below 50 % of the predicted value)."
    else:
        grade = "GOLD 4"
        detail = "GOLD 4: very severe airflow limitation (FEV1 below 30 % of the predicted value)."

    notes = [
        "The grade is read from the post-bronchodilator FEV1.",
        "The grade is of the airflow limitation. It does not describe the "
        "symptoms, and it is not a treatment.",
    ]
    if fev1_fvc_ratio_percent is not None:
        ratio = float(fev1_fvc_ratio_percent)
        if ratio < 70:
            notes.append(
                "The ratio of the FEV1 to the FVC is below 0.70, which meets "
                "the definition of an airflow obstruction."
            )
        else:
            notes.append(
                "The ratio of the FEV1 to the FVC is 0.70 or above, so the "
                "definition of an airflow obstruction is not met on this "
                "value."
            )

    return {
        "band": grade,
        "detail": detail,
        "notes": notes,
    }
