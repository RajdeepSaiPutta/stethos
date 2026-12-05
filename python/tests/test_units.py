"""The unit guard: a number in the wrong unit must never become a number.

A creatinine of 800 µmol/L read as 800 mg/dL gives a Cockcroft-Gault
clearance of 0.1 mL/min. The guard refuses the value and names the
unit it was probably typed in.
"""

from __future__ import annotations

import pytest

from clinical import compute
from clinical.units import (
    UnitError,
    check_unit,
    check_units,
    kpa_to_mmhg,
    mmhg_to_kpa,
)


def test_the_pressure_conversion_is_the_definition_of_the_millimetre_of_mercury():
    assert kpa_to_mmhg(1) == pytest.approx(7.500616827041698, rel=1e-12)
    assert mmhg_to_kpa(760) == pytest.approx(101.325, rel=1e-6)


def test_a_creatinine_in_micromoles_per_litre_is_refused_with_the_conversion():
    with pytest.raises(UnitError) as caught:
        compute("ckd_epi_2021", {
            "age": 68,
            "sex": "male",
            "creatinine_mg_dl": 800,
        })
    message = str(caught.value)
    assert "mg/dL" in message
    assert "µmol/L" in message
    # 800 / 88.4 = 9.05 mg/dL
    assert "9.05" in message


def test_a_creatinine_in_milligrams_per_decilitre_is_accepted():
    result = compute("ckd_epi_2021", {
        "age": 68,
        "sex": "male",
        "creatinine_mg_dl": 1.1,
    })
    assert result["score"] == pytest.approx(73.1, abs=0.3)


def test_a_pa_co2_in_kilopascals_is_refused_with_the_conversion():
    with pytest.raises(UnitError) as caught:
        compute("abg", {
            "ph": 7.35,
            "paco2_mmhg": 6.7,
            "hco3_mmol_l": 24,
            "pao2_mmhg": 90,
        })
    message = str(caught.value)
    assert "kPa" in message
    assert "50.25" in message  # 6.7 kPa = 50.25 mmHg


def test_a_weight_that_carries_its_unit_is_converted():
    result = compute("cockcroft_gault", {
        "age": 68,
        "weight_kg": "220 lb",
        "sex": "male",
        "creatinine_mg_dl": 1.1,
    })
    # 220 lb = 99.79 kg, and the clearance follows the converted weight.
    assert result["score"] == pytest.approx(91.0, abs=0.5)


def test_a_creatinine_that_carries_its_unit_is_converted():
    result = compute("ckd_epi_2021", {
        "age": 68,
        "sex": "male",
        "creatinine_mg_dl": "800 umol/L",
    })
    # 800 umol/L = 9.05 mg/dL, which is a different eGFR from the one
    # that 800 mg/dL would give.
    assert result["score"] == pytest.approx(5.8, abs=0.2)


def test_a_value_outside_every_unit_is_refused_without_a_conversion():
    from clinical.units import UnitGuard

    with pytest.raises(UnitError) as caught:
        check_unit(UnitGuard("weight_kg", "kg", 20, 300), 17.5)
    message = str(caught.value)
    assert "outside the plausible range" in message
    # 17.5 is not a plausible number of pounds either, so no conversion
    # is offered.
    assert "lb" not in message


def test_a_value_that_was_not_measured_is_left_alone():
    # An absent value is absent: the guard does not make it an error,
    # and the rule that needs it says which variable it missed.
    check_units("ckd_epi_2021", {"age": 68, "sex": "male"})


def test_a_value_inside_its_own_range_is_never_touched():
    check_units("abg", {
        "ph": 7.4,
        "paco2_mmhg": 40,
        "hco3_mmol_l": 24,
        "pao2_mmhg": 95,
    })


def test_the_albumin_of_a_grams_per_litre_report_is_refused():
    with pytest.raises(UnitError) as caught:
        compute("acid_base_solver", {
            "ph": 7.32,
            "paco2_mmhg": 36,
            "hco3_mmol_l": 19,
            "sodium_mmol_l": 138,
            "chloride_mmol_l": 104,
            "albumin_g_dl": 38,
        })
    assert "g/L" in str(caught.value)
    assert "3.80" in str(caught.value)
