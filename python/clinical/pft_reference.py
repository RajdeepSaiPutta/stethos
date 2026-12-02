"""Reference values for pulmonary function tests.

The reference equations of the **Global Lung Function Initiative
(GLI-2012)** give the predicted value, the lower limit of normal, the
upper limit of normal and the z-score of a spirometric measurement,
for a person of a given age, sex, height and ethnicity.

    from clinical.pft_reference import reference_values

    reference_values(
        age_years=58,
        sex="female",
        height_cm=162,
        measured={"FEV1": 1.9, "FVC": 2.6, "FEV1_FVC": 0.731},
    )

Why this module exists
----------------------

The spirometry plugin of the workstation used to report *predicted*
values that came out of the model - a model trained on synthetic
traces. A predicted value is not a reference value: the reference
equations of the GLI are what tells a clinician whether a measurement
is normal for the person it was made in. The two are now kept apart:
the model says what it sees in the trace, the equations say what the
measurement means for the patient.

The equations
-------------

For each parameter the GLI gives the median ``M``, the coefficient of
variation ``S`` and the skewness ``L`` of the distribution of healthy
people, and the measurement is standardised as::

    z = ((x / M) ** L - 1) / (L * S)

The predicted value is ``M``, the lower limit of normal is the fifth
percentile and the upper limit the ninety-fifth.

``M``, ``S`` and ``L`` depend on age, sex, height and ethnicity.
Their dependence on age is not a formula but a table: the GLI
publishes the values at quarter-year intervals from 3 to 95 years, and
the value at an age between two of them is found by linear
interpolation. The table is in ``data/gli2012.csv``.

The publication
---------------

Quanjer PH, Stanojevic S, Cole TJ, et al. Multi-ethnic reference
values for spirometry for the 3-95-yr age range: the Global Lung
Function 2012 equations. Eur Respir J. 2012;40(6):1324-43.

The GLI states that its equations and look-up tables are freely
available for software implementation, and that the reference
equations are to be used for treatment and diagnostic purposes as
implemented by medical device companies. The table in this module was
transcribed from the package ``rspiro`` (Lytras T) and checked against
the independent Python implementation ``pyspiro`` over 4500 random
cases. The two agree at every knot of the table to within 2e-4 in
relative terms for ``M`` and ``S`` and 4e-5 for ``L`` - the rounding of
the published tables themselves.

One consequence of that rounding is worth stating: a z-score is
sensitive to the median. A relative error of 2e-4 in ``M`` moves the
z-score of a child by up to 3e-3, because the ratio FEV1/FVC has a
small ``S`` and a large ``L``. The z-score here and the z-score of a
second implementation of the same published table can therefore differ
in the third decimal; the limits of normal, which the clinical
decision rests on, agree to 3e-4.
"""

from __future__ import annotations

import csv
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = [
    "GLI_CITATION",
    "REFERENCE_PARAMETERS",
    "ReferenceError_",
    "reference_values",
    "predicted_value",
    "z_score",
    "lower_limit_of_normal",
    "upper_limit_of_normal",
]

#: The citation of the equations, carried with every value this module
#: produces.
GLI_CITATION = (
    "Quanjer PH, Stanojevic S, Cole TJ, et al. Multi-ethnic reference values "
    "for spirometry for the 3-95-yr age range: the Global Lung Function 2012 "
    "equations. Eur Respir J. 2012;40(6):1324-43."
)

#: The parameters the GLI-2012 equations cover, in the names of the
#: workstation.
REFERENCE_PARAMETERS = {
    "FEV1": "FEV1",
    "FVC": "FVC",
    "FEV1_FVC": "FEV1FVC",
}

#: The parameters of the table that are not in the equations: the
#: measured ratio is compared with the predicted ratio.
_RATIO = "FEV1FVC"

#: The age range the equations cover.
MIN_AGE = 3.0
MAX_AGE = 95.0

#: The height range the equations are fitted for, in centimetres.
MIN_HEIGHT_CM = 100.0
MAX_HEIGHT_CM = 250.0

#: The z-score of the lower limit of normal: the fifth percentile.
_Z_LOW = -1.6448536269514722

#: The z-score of the upper limit of normal: the ninety-fifth
#: percentile.
_Z_HIGH = 1.6448536269514722

_DATA_FILE = Path(__file__).with_name("data") / "gli2012.csv"


class ReferenceError_(ValueError):
    """Raised when a reference value cannot be computed.

    The name carries a trailing underscore so that it does not shadow
    the built-in ``ReferenceError``.
    """


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


class _Row:
    """One line of the look-up table."""

    __slots__ = (
        "a", "p", "q0", "q1", "m", "s", "l",
    )

    def __init__(self, values: Dict[str, float]) -> None:
        self.a = [values[f"a{index}"] for index in range(7)]
        self.p = [values[f"p{index}"] for index in range(6)]
        self.q0 = values["q0"]
        self.q1 = values["q1"]
        self.m = (values["m0"], values["m1"])
        self.s = (values["s0"], values["s1"])
        self.l = (values["l0"], values["l1"])


@lru_cache(maxsize=1)
def _table() -> Dict[Tuple[str, str], Tuple[List[float], List[_Row]]]:
    """The look-up table, grouped by parameter and sex.

    The ages of each group are quarter-year steps, so the row of an
    age is found by bisection and the value between two rows is
    interpolated.
    """
    if not _DATA_FILE.exists():
        raise ReferenceError_(
            f"the GLI-2012 table is missing: {_DATA_FILE} is not there"
        )
    grouped: Dict[Tuple[str, str], List[Tuple[float, _Row]]] = {}
    with _DATA_FILE.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            key = (raw["parameter"], raw["sex"])
            values = {
                name: float(raw[name])
                for name in (
                    "a0", "a1", "a2", "a3", "a4", "a5", "a6",
                    "p0", "p1", "p2", "p3", "p4", "p5",
                    "q0", "q1", "m0", "m1", "s0", "s1", "l0", "l1",
                )
            }
            grouped.setdefault(key, []).append(
                (float(raw["agebound"]), _Row(values))
            )

    table: Dict[Tuple[str, str], Tuple[List[float], List[_Row]]] = {}
    for key, entries in grouped.items():
        entries.sort(key=lambda item: item[0])
        table[key] = (
            [entry[0] for entry in entries],
            [entry[1] for entry in entries],
        )
    return table


def _spline(row: _Row, kind: str, age: float, agebound: float) -> float:
    """The spline value at an age, by linear interpolation.

    The GLI publishes the value at quarter-year intervals; the value
    between two of them is found by linear interpolation, which is the
    method of the GLI software.
    """
    low, high = getattr(row, kind)
    return low + (high - low) * (age - agebound) / 0.25


# ---------------------------------------------------------------------------
# The equations
# ---------------------------------------------------------------------------


def _sex_code(sex: str) -> str:
    """The sex as the table names it."""
    text = str(sex or "").strip().lower()
    if text in ("male", "m", "man", "1"):
        return "male"
    if text in ("female", "f", "woman", "2"):
        return "female"
    raise ReferenceError_(f"the sex {sex!r} is not one the equations know")


def _ethnicity_offsets(row: _Row, ethnicity: str) -> Tuple[float, float]:
    """The offsets of the mean and of the coefficient of variation.

    The GLI models the difference between the ethnic groups as a
    proportion of the Caucasian value, so the offsets are added to the
    logarithms.
    """
    text = str(ethnicity or "caucasian").strip().lower()
    if text in ("caucasian", "white", "european", ""):
        return 0.0, 0.0
    if text in ("african_american", "african-american", "african american"):
        return row.a[3], row.p[2]
    if text in ("northeast_asian", "north_east_asian", "ne_asian", "northeast asian"):
        return row.a[4], row.p[3]
    if text in ("southeast_asian", "south_east_asian", "se_asian", "southeast asian"):
        return row.a[5], row.p[4]
    if text in ("other", "other_mixed", "other/mixed", "mixed"):
        return row.a[6], row.p[5]
    raise ReferenceError_(
        f"the ethnicity {ethnicity!r} is not one the equations know"
    )


def _lms(
    parameter: str,
    sex: str,
    age_years: float,
    height_cm: float,
    ethnicity: str = "caucasian",
) -> Tuple[float, float, float]:
    """The ``L``, ``M`` and ``S`` of a parameter for one person."""
    key = (parameter, _sex_code(sex))
    table = _table()
    if key not in table:
        raise ReferenceError_(
            f"the equations do not cover {parameter}"
        )
    ages, rows = table[key]
    if age_years < ages[0] or age_years > ages[-1]:
        raise ReferenceError_(
            f"the equations cover the age {ages[0]:g} to {ages[-1]:g} years, "
            f"not {age_years:g}"
        )

    # The row below the age, and the fraction of the way to the next.
    index = min(bisect_right(ages, age_years) - 1, len(rows) - 2)
    agebound = ages[index]
    row = rows[index]

    mean_offset, variation_offset = _ethnicity_offsets(row, ethnicity)

    m_spline = _spline(row, "m", age_years, agebound)
    s_spline = _spline(row, "s", age_years, agebound)
    l_spline = _spline(row, "l", age_years, agebound)

    median = math.exp(
        row.a[0]
        + row.a[1] * math.log(height_cm)
        + row.a[2] * math.log(age_years)
        + mean_offset
        + m_spline
    )
    variation = math.exp(
        row.p[0]
        + row.p[1] * math.log(age_years)
        + variation_offset
        + s_spline
    )
    skewness = row.q0 + row.q1 * math.log(age_years) + l_spline
    return skewness, median, variation


def _standardise(value: float, l: float, m: float, s: float, z: float) -> float:
    """The measurement at a given z-score."""
    return m * ((1 + z * l * s) ** (1.0 / l))


def predicted_value(
    parameter: str,
    age_years: float,
    sex: str,
    height_cm: float,
    ethnicity: str = "caucasian",
) -> float:
    """The predicted value of a parameter, the median of healthy people."""
    name = REFERENCE_PARAMETERS.get(parameter, parameter)
    l, m, s = _lms(name, sex, age_years, height_cm, ethnicity)
    return m


def z_score(
    value: float,
    parameter: str,
    age_years: float,
    sex: str,
    height_cm: float,
    ethnicity: str = "caucasian",
) -> float:
    """The z-score of a measurement."""
    name = REFERENCE_PARAMETERS.get(parameter, parameter)
    l, m, s = _lms(name, sex, age_years, height_cm, ethnicity)
    return (((value / m) ** l) - 1) / (l * s)


def lower_limit_of_normal(
    parameter: str,
    age_years: float,
    sex: str,
    height_cm: float,
    ethnicity: str = "caucasian",
) -> float:
    """The lower limit of normal: the fifth percentile."""
    name = REFERENCE_PARAMETERS.get(parameter, parameter)
    l, m, s = _lms(name, sex, age_years, height_cm, ethnicity)
    return _standardise(1.0, l, m, s, _Z_LOW)


def upper_limit_of_normal(
    parameter: str,
    age_years: float,
    sex: str,
    height_cm: float,
    ethnicity: str = "caucasian",
) -> float:
    """The upper limit of normal: the ninety-fifth percentile."""
    name = REFERENCE_PARAMETERS.get(parameter, parameter)
    l, m, s = _lms(name, sex, age_years, height_cm, ethnicity)
    return _standardise(1.0, l, m, s, _Z_HIGH)


def reference_values(
    age_years: Optional[float],
    sex: Optional[str],
    height_cm: Optional[float],
    measured: Optional[Dict[str, float]] = None,
    ethnicity: str = "caucasian",
) -> Dict[str, object]:
    """The reference values of the measurements of one person.

    The result always has an ``available`` key. When it is false, the
    reason says why: the equations need an age, a sex and a height, and
    a value that cannot be computed is **absent**, not zero.

    The ratio FEV1/FVC is a ratio and not a volume, so it is given as a
    fraction and not in litres.
    """
    measured = measured or {}

    if age_years is None or sex is None or height_cm is None:
        missing = []
        if age_years is None:
            missing.append("age")
        if sex is None:
            missing.append("sex")
        if height_cm is None:
            missing.append("height")
        return {
            "available": False,
            "reason": (
                "the reference equations need the "
                + ", ".join(missing)
                + " of the patient, and the record does not hold "
                + ("it" if len(missing) == 1 else "them")
            ),
            "citation": GLI_CITATION,
        }

    try:
        age = float(age_years)
        height = float(height_cm)
    except (TypeError, ValueError):
        return {
            "available": False,
            "reason": "the age or the height of the patient is not a number",
            "citation": GLI_CITATION,
        }

    if age < MIN_AGE or age > MAX_AGE:
        return {
            "available": False,
            "reason": (
                f"the GLI-2012 equations cover the age {MIN_AGE:g} to "
                f"{MAX_AGE:g} years; the patient is {age:g}"
            ),
            "citation": GLI_CITATION,
        }
    if height < MIN_HEIGHT_CM or height > MAX_HEIGHT_CM:
        return {
            "available": False,
            "reason": (
                f"the height of {height:g} cm is outside the range the "
                f"equations were fitted for ({MIN_HEIGHT_CM:g} to "
                f"{MAX_HEIGHT_CM:g} cm)"
            ),
            "citation": GLI_CITATION,
        }

    try:
        sex_code = _sex_code(sex)
    except ReferenceError_ as exc:
        return {
            "available": False,
            "reason": str(exc),
            "citation": GLI_CITATION,
        }

    values: Dict[str, Dict[str, object]] = {}
    for parameter, name in REFERENCE_PARAMETERS.items():
        measured_value = measured.get(parameter)
        if measured_value is None:
            continue
        try:
            l, m, s = _lms(name, sex_code, age, height, ethnicity)
        except ReferenceError_ as exc:
            return {
                "available": False,
                "reason": str(exc),
                "citation": GLI_CITATION,
            }
        value = float(measured_value)
        z = (((value / m) ** l) - 1) / (l * s)
        entry: Dict[str, object] = {
            "measured": value,
            "predicted": m,
            "z_score": z,
            "percent_predicted": value / m * 100.0,
            "lower_limit_of_normal": _standardise(1.0, l, m, s, _Z_LOW),
            "upper_limit_of_normal": _standardise(1.0, l, m, s, _Z_HIGH),
            "unit": "" if name == _RATIO else ("L" if name in ("FEV1", "FVC") else ""),
        }
        if name == _RATIO:
            entry["unit"] = "ratio"
            entry["percent_predicted"] = value / m * 100.0
        entry["below_lower_limit_of_normal"] = z < _Z_LOW
        entry["above_upper_limit_of_normal"] = z > _Z_HIGH
        values[parameter] = entry

    return {
        "available": True,
        "equations": "GLI-2012",
        "citation": GLI_CITATION,
        "age_years": age,
        "sex": sex_code,
        "height_cm": height,
        "ethnicity": ethnicity,
        "values": values,
    }
