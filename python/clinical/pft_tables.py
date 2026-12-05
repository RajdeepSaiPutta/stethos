"""The published look-up tables of the lung function reference equations.

Four sets of tables are read here. Each of them is the table the
authors published, and each of them is read the way the authors read
it: the value at an age between two rows of the table is found by
linear interpolation, and the closed-form terms of the equation use
the exact age.

* the **GLI-2017** tables of the carbon monoxide transfer factor, of
  Stanojevic et al. (Eur Respir J 2017;50(3):1700010, with the
  correction of Eur Respir J 2020;56(4):1750010);
* the **GLI-2021** tables of the static lung volumes, of Hall et al.
  (Eur Respir J 2021;57(3):2000289);
* the **GLI global (2022)** tables of the spirometry, of Bowerman et
  al. (Am J Respir Crit Care Med 2023;207(6):768-774);
* the **Hankinson 1999** tables of the peak flow and of the FEF25-75,
  of Hankinson et al. (Am J Respir Crit Care Med 1999;159(1):179-187).

Where the tables come from
--------------------------

The tables are transcribed from the ``pyspiro`` package of Hendrik
Pott, Bernd Schmeck, Dominik Heider and Roman Martin, which is
distributed under the MIT licence and which carries the tables in the
form the authors published them. The transcription is a copy of the
published columns into a comma-separated file with the same numbers;
``scripts/write_pft_reference_tables.py`` writes the files and the
notice of the licence travels with them in
``python/clinical/data/pft/LICENSE-pyspiro``.

The arithmetic of this module is checked against ``pyspiro`` itself
over a grid of ages, sexes and heights, and the check is in the test
suite: ``python/tests/test_pft_reference_tables.py``.

What the tables do not say
--------------------------

A table that is read outside the population it was fitted for gives a
number that is not a reference value. Every table here carries the
population and the age range it was fitted for, and the module refuses
an age outside that range rather than extrapolating.
"""

from __future__ import annotations

import csv
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

__all__ = [
    "TableError",
    "SplineLmsTable",
    "gli_2017_table",
    "gli_2021_table",
    "bowerman_2022_table",
    "hankinson_1999_rows",
]


_DATA = Path(__file__).with_name("data") / "pft"

#: The step between two rows of every GLI table, in years.
AGE_STEP = 0.25


class TableError(ValueError):
    """Raised when a reference value cannot be computed.

    The name carries a trailing underscore so that it does not shadow
    the built-in ``ReferenceError`` of the other module.
    """


# ---------------------------------------------------------------------------
# The reader of a GLI table
# ---------------------------------------------------------------------------


class SplineLmsTable:
    """One published GLI look-up table.

    A table is two files: a **spline** file with one row per age and
    the three spline values of every parameter and every sex, and a
    **coefficient** file with the closed-form terms.

    The columns of the spline file are named
    ``<PARAM>_<males|females>_<M|S|L>spline`` and the rows of the
    coefficient file are named ``a0``, ``a1``, ``a2``, ``p0``, ``p1``,
    ``q0`` and ``q1``, with one column per parameter and sex.

    The equation is given by the caller, because the three families of
    tables do not use the same functional form.
    """

    def __init__(
        self,
        splines_name: str,
        coefficients_name: str,
        equation: Callable[..., Tuple[float, float, float]],
        *,
        min_age: float,
        max_age: float,
    ) -> None:
        self._splines_path = _DATA / splines_name
        self._coefficients_path = _DATA / coefficients_name
        self._equation = equation
        self.min_age = min_age
        self.max_age = max_age
        self._ages: List[float] = []
        self._spline_columns: Dict[str, Dict[str, List[Optional[float]]]] = {}
        self._coefficients: Dict[str, Dict[str, float]] = {}
        self._load()

    # -- the loading ---------------------------------------------------------

    def _load(self) -> None:
        if not self._splines_path.exists():
            raise TableError(f"the look-up table is missing: {self._splines_path}")
        if not self._coefficients_path.exists():
            raise TableError(
                f"the coefficient table is missing: {self._coefficients_path}"
            )

        with self._splines_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise TableError(f"the look-up table is empty: {self._splines_path}")

        self._ages = [float(row["age"]) for row in rows]
        for index, row in enumerate(rows):
            for column, value in row.items():
                if column == "age" or not column:
                    continue
                text = (value or "").strip()
                if text == "":
                    # A blank cell is a spline that the table does not
                    # use, and it is zero rather than missing.
                    self._spline_columns.setdefault(column, {})[index] = 0.0
                else:
                    self._spline_columns.setdefault(column, {})[index] = float(text)

        with self._coefficients_path.open(newline="", encoding="utf-8") as handle:
            coefficient_rows = list(csv.DictReader(handle))
        for row in coefficient_rows:
            name = (row.get("var") or "").strip()
            if not name:
                continue
            for column, value in row.items():
                if column == "var" or not column:
                    continue
                text = (value or "").strip()
                if text == "":
                    continue
                self._coefficients.setdefault(column, {})[name] = float(text)

    # -- the look-up ---------------------------------------------------------

    def _spline(self, column: str, age: float) -> float:
        """The spline value at an age, by linear interpolation."""
        values = self._spline_columns.get(column)
        if values is None:
            raise TableError(f"the table has no column {column}")
        index = min(
            max(bisect_right(self._ages, age) - 1, 0), len(self._ages) - 1
        )
        lower_age = self._ages[index]
        if index + 1 >= len(self._ages):
            return values[index]
        upper_age = self._ages[index + 1]
        weight = (age - lower_age) / (upper_age - lower_age)
        lower = values[index]
        upper = values[index + 1]
        return lower + (upper - lower) * weight

    def _coefficient(self, column: str, name: str, default: float = 0.0) -> float:
        return self._coefficients.get(column, {}).get(name, default)

    def lms(
        self,
        parameter: str,
        sex: str,
        age_years: float,
        height_cm: float,
    ) -> Tuple[float, float, float]:
        """The ``L``, ``M`` and ``S`` of a parameter for one person."""
        age = float(age_years)
        height = float(height_cm)
        if age < self.min_age or age > self.max_age:
            raise TableError(
                f"the table covers the age {self.min_age:g} to {self.max_age:g} "
                f"years, not {age:g}"
            )
        if height <= 0:
            raise TableError("the height has to be positive")

        sex_name = "males" if sex == "male" else "females"
        column = f"{parameter}_{sex_name}"
        m_spline = self._spline(f"{column}_Mspline", age)
        s_spline = self._spline(f"{column}_Sspline", age)
        l_spline = self._spline(f"{column}_Lspline", age)

        return self._equation(
            self, column, parameter, age, height, m_spline, s_spline, l_spline
        )

    def coefficient(self, column: str, name: str, default: float = 0.0) -> float:
        """One closed-form coefficient of the table."""
        return self._coefficient(column, name, default)


# ---------------------------------------------------------------------------
# The equations of the three families
# ---------------------------------------------------------------------------


def _gli_2017_equation(
    table: SplineLmsTable,
    column: str,
    parameter: str,
    age: float,
    height: float,
    m_spline: float,
    s_spline: float,
    l_spline: float,
) -> Tuple[float, float, float]:
    """The GLI-2017 equation of the transfer factor.

    ``L = q0``; ``M = exp(a0 + a1 ln(height) + a2 ln(age) + Mspline)``;
    ``S = exp(p0 + p1 ln(age) + Sspline)``.
    """
    skewness = table.coefficient(column, "q0")
    median = math.exp(
        table.coefficient(column, "a0")
        + table.coefficient(column, "a1") * math.log(height)
        + table.coefficient(column, "a2") * math.log(age)
        + m_spline
    )
    variation = math.exp(
        table.coefficient(column, "p0")
        + table.coefficient(column, "p1") * math.log(age)
        + s_spline
    )
    return skewness, median, variation


def _gli_2021_equation(
    table: SplineLmsTable,
    column: str,
    parameter: str,
    age: float,
    height: float,
    m_spline: float,
    s_spline: float,
    l_spline: float,
) -> Tuple[float, float, float]:
    """The GLI-2021 equation of the static lung volumes.

    The table of Hall et al. does not use one functional form for every
    index, and the form is part of the published equation:

    * FRC and TLC use the logarithm of the age and of the height;
    * RV and RV/TLC use the age and the height themselves;
    * ERV, IC and VC use the age and the logarithm of the height.

    The coefficient of variation of the FRC uses the logarithm of the
    age and the coefficient of variation of every other index uses the
    age itself.  The ERV, the IC and the VC have no age-varying spline
    in the coefficient of variation at all.
    """
    skewness = table.coefficient(column, "q0")
    a0 = table.coefficient(column, "a0")
    a1 = table.coefficient(column, "a1")
    a2 = table.coefficient(column, "a2")
    p0 = table.coefficient(column, "p0")
    p1 = table.coefficient(column, "p1")

    if parameter in ("FRC", "TLC"):
        age_term, height_term = math.log(age), math.log(height)
    elif parameter in ("RV", "RV_TLC"):
        age_term, height_term = age, height
    else:  # ERV, IC, VC
        age_term, height_term = age, math.log(height)

    median = math.exp(a0 + a1 * age_term + a2 * height_term + m_spline)

    if parameter == "FRC":
        variation = math.exp(p0 + p1 * math.log(age) + s_spline)
    elif parameter in ("TLC", "RV", "RV_TLC"):
        variation = math.exp(p0 + p1 * age + s_spline)
    else:  # ERV, IC, VC
        variation = math.exp(p0 + p1 * age)

    return skewness, median, variation


def _bowerman_2022_equation(
    table: SplineLmsTable,
    column: str,
    parameter: str,
    age: float,
    height: float,
    m_spline: float,
    s_spline: float,
    l_spline: float,
) -> Tuple[float, float, float]:
    """The GLI global (2022) equation of the spirometry.

    The skewness of the FEV1 and of the FVC is a constant and the
    skewness of the ratio carries the logarithm of the age.
    """
    if parameter == "FEV1FVC":
        skewness = (
            table.coefficient(column, "q0")
            + table.coefficient(column, "q1") * math.log(age)
        )
    else:
        skewness = table.coefficient(column, "q0")
    median = math.exp(
        table.coefficient(column, "a0")
        + table.coefficient(column, "a1") * math.log(height)
        + table.coefficient(column, "a2") * math.log(age)
        + m_spline
    )
    variation = math.exp(
        table.coefficient(column, "p0")
        + table.coefficient(column, "p1") * math.log(age)
        + s_spline
    )
    return skewness, median, variation


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def gli_2017_table() -> SplineLmsTable:
    """The GLI-2017 table of the carbon monoxide transfer factor."""
    return SplineLmsTable(
        "gli2017_splines.csv",
        "gli2017_coefficients.csv",
        _gli_2017_equation,
        min_age=5.0,
        max_age=90.0,
    )


@lru_cache(maxsize=1)
def gli_2021_table() -> SplineLmsTable:
    """The GLI-2021 table of the static lung volumes."""
    return SplineLmsTable(
        "gli2021_splines.csv",
        "gli2021_coefficients.csv",
        _gli_2021_equation,
        min_age=5.0,
        max_age=80.0,
    )


@lru_cache(maxsize=1)
def bowerman_2022_table() -> SplineLmsTable:
    """The GLI global (2022) table of the spirometry."""
    return SplineLmsTable(
        "bowerman2022_splines.csv",
        "bowerman2022_coefficients.csv",
        _bowerman_2022_equation,
        min_age=3.0,
        max_age=95.0,
    )


@lru_cache(maxsize=1)
def hankinson_1999_rows() -> List[Dict[str, str]]:
    """The rows of the Hankinson 1999 tables of the PEF and of the FEF25-75."""
    path = _DATA / "hankinson1999.csv"
    if not path.exists():
        raise TableError(f"the look-up table is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
