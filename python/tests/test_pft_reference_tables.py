"""A check of the look-up tables against an independent transcription.

The tables of the app are read from the files of ``python/clinical/data/pft``.
The same tables are published in the ``pyspiro`` package of Pott,
Schmeck, Heider and Martin, which is distributed under the MIT licence.
The two are the same numbers, and this test says so: it evaluates the
equations of the app and the equations of ``pyspiro`` over a grid of
ages, sexes and heights and compares the answers.

The test is skipped when ``pyspiro`` is not installed, because it is a
check of the transcription and not a dependency of the app.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from clinical.pft_tables import (  # noqa: E402
    bowerman_2022_table,
    gli_2017_table,
    gli_2021_table,
)

pyspiro = pytest.importorskip("pyspiro")


# -- the GLI-2017 table of the transfer factor --------------------------------


def test_the_gli_2017_table_agrees_with_pyspiro():
    from pyspiro.src.diffusion.GLI_2017 import GLI_2017
    from pyspiro.src.diffusion.GLI_2017 import GLI_2017 as _  # noqa: F401

    reference = GLI_2017()
    table = gli_2017_table()
    parameters = {
        "TLCO": reference.Parameters.TLCO,
        "DLCO": reference.Parameters.DLCO,
        "KCO_SI": reference.Parameters.KCO_SI,
        "KCO_trad": reference.Parameters.KCO_trad,
        "VA": reference.Parameters.VA,
    }

    for sex, sex_code in (("male", 1), ("female", 0)):
        for age in (5.5, 12.0, 30.25, 45.75, 67.0, 89.5):
            for height in (120.0, 155.0, 172.5, 195.0):
                for name, parameter in parameters.items():
                    expected = reference.lms(sex_code, age, height, parameter, None)
                    actual = table.lms(name, sex, age, height)
                    for got, want in zip(actual, expected):
                        assert got == pytest.approx(float(want), rel=1e-9), (
                            name, sex, age, height
                        )


# -- the GLI-2021 table of the static lung volumes ----------------------------


def test_the_gli_2021_table_agrees_with_pyspiro():
    from pyspiro.src.volumes.GLI_2021 import GLI_2021

    reference = GLI_2021()
    table = gli_2021_table()
    parameters = {
        "FRC": reference.Parameters.FRC,
        "TLC": reference.Parameters.TLC,
        "RV": reference.Parameters.RV,
        "RV_TLC": reference.Parameters.RV_TLC,
        "ERV": reference.Parameters.ERV,
        "IC": reference.Parameters.IC,
        "VC": reference.Parameters.VC,
    }

    for sex, sex_code in (("male", 1), ("female", 0)):
        for age in (5.5, 12.0, 30.25, 45.75, 67.0, 79.5):
            for height in (120.0, 155.0, 172.5, 195.0):
                for name, parameter in parameters.items():
                    expected = reference.lms(sex_code, age, height, parameter, None)
                    actual = table.lms(name, sex, age, height)
                    for got, want in zip(actual, expected):
                        assert got == pytest.approx(float(want), rel=1e-9), (
                            name, sex, age, height
                        )


# -- the GLI global (2022) table of the spirometry ----------------------------


def test_the_bowerman_2022_table_agrees_with_pyspiro():
    from pyspiro.src.spirometry.BOWERMAN_2022 import BOWERMAN_2022

    reference = BOWERMAN_2022()
    table = bowerman_2022_table()
    parameters = {
        "FEV1": reference.Parameters.FEV1,
        "FVC": reference.Parameters.FVC,
        "FEV1FVC": reference.Parameters.FEV1FVC,
    }

    for sex, sex_code in (("male", 1), ("female", 0)):
        for age in (3.5, 10.0, 30.25, 45.75, 67.0, 94.5):
            for height in (100.0, 140.0, 172.5, 195.0):
                for name, parameter in parameters.items():
                    expected = reference.lms(sex_code, age, height, parameter, None)
                    actual = table.lms(name, sex, age, height)
                    for got, want in zip(actual, expected):
                        assert got == pytest.approx(float(want), rel=1e-9), (
                            name, sex, age, height
                        )
