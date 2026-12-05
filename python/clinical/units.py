"""Units, and the guard that stops a wrong unit from becoming a wrong number.

A clinical score is arithmetic. The arithmetic is only as good as the
unit of the number that went into it, and a unit mix-up does not fail
loudly: a creatinine of 800 µmol/L read as 800 mg/dL gives a Cockcroft-
Gault clearance of 0.1 mL/min and an eGFR of 0.6, and both look like a
number.

Every input of the clinical rules therefore carries the unit it is
expected in, and the range a value of that unit can plausibly have. A
value outside the range is **refused** with a message that names the
unit, the plausible range and the converted value when the number looks
like it was entered in another unit.

    from clinical.units import check_units

    check_units("ckd_epi_2021", {"creatinine_mg_dl": 800})
    # UnitError: creatinine_mg_dl is 800 mg/dL, outside the plausible
    # range 0.1 to 20 mg/dL. 800 looks like µmol/L: 800 µmol/L is
    # 9.05 mg/dL.

The conversions come from the units themselves and not from a rule:

* 1 kPa is 7.500616827041698 mmHg, the definition of the millimetre of
  mercury;
* 1 µmol/L of creatinine is 1/88.4 mg/dL, the molar mass of creatinine
  over 1000;
* 1 µmol/L of bilirubin is 1/17.1 mg/dL, the molar mass of bilirubin over
  1000;
* 1 g/dL is 10 g/L;
* 1 inch is 2.54 cm, the international inch;
* 1 lb is 0.45359237 kg, the international pound.

The guard refuses; it never guesses. A value that is outside the range
of its own unit and does not fall in the range of any other unit is
reported as outside the range and not converted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "UnitError",
    "UnitGuard",
    "UNIT_GUARDS",
    "MMHG_PER_KPA",
    "check_units",
    "check_unit",
    "kpa_to_mmhg",
    "mmhg_to_kpa",
]


class UnitError(ValueError):
    """Raised when a value cannot be a value of the unit it was entered in."""


#: One kilopascal in millimetres of mercury, from the definition of the
#: millimetre of mercury.
MMHG_PER_KPA = 7.500616827041698

#: The molar mass of creatinine, in mg/mol.
_CREATININE_MOLAR_MASS = 88.4

#: The molar mass of bilirubin, in mg/mol.
_BILIRUBIN_MOLAR_MASS = 17.1

#: The international inch, in centimetres.
CM_PER_INCH = 2.54

#: The international pound, in kilograms.
KG_PER_LB = 0.45359237


def kpa_to_mmhg(value: float) -> float:
    """A pressure in kilopascals, in millimetres of mercury."""
    return value * MMHG_PER_KPA


def mmhg_to_kpa(value: float) -> float:
    """A pressure in millimetres of mercury, in kilopascals."""
    return value / MMHG_PER_KPA


@dataclass(frozen=True)
class UnitGuard:
    """One input, the unit it is entered in, and the range it can have.

    ``alternatives`` holds the other units a clinician might type the
    value in, as ``(name, factor, low, high)``. The factor converts the
    alternative into the canonical unit, so a value of 800 in µmol/L of
    creatinine becomes 800/88.4 = 9.05 mg/dL.
    """

    parameter: str
    unit: str
    low: float
    high: float
    alternatives: Tuple[Tuple[str, float, float, float], ...] = field(default=())

    def canonical_range(self) -> Tuple[float, float]:
        """The range of the value in its own unit."""
        return (self.low, self.high)

    def convert(self, value: float, name: str, factor: float) -> float:
        """The value converted from another unit into the canonical one."""
        return value * factor

    def alternative_for(self, value: float) -> Optional[Tuple[str, float]]:
        """The unit the value looks like it was entered in, if any.

        Returns the name of the unit and the converted value, or None
        when the value does not fit any of the other units either.
        """
        for name, factor, low, high in self.alternatives:
            converted = self.convert(value, name, factor)
            if low <= converted <= high:
                return (name, converted)
        return None


def _gas_pressures() -> Tuple[Tuple[str, float, float, float], ...]:
    """The kilopascal range of a blood gas pressure.

    The bounds are in the canonical unit, because the check compares the
    **converted** value against them.
    """
    return (("kPa", MMHG_PER_KPA, 10.0, 700.0),)


#: The guards of the inputs whose unit a clinician can get wrong.
#:
#: The key is the identifier of the instrument, the value the list of
#: the inputs of that instrument that carry a unit guard. The bounds of
#: an alternative unit are in the **canonical** unit, because the check
#: compares the converted value against them.
#:
#: The range of a guard is the range the form itself declares. The
#: guard does not tighten it: the rule decides which values it accepts,
#: and a guard that disagreed with the form would refuse a value the
#: form allows. What the guard adds is the **other** unit and the
#: converted value, so that a number typed in kPa or in µmol/L is
#: refused with the conversion in the message.
UNIT_GUARDS: Dict[str, List[UnitGuard]] = {
    "abg": [
        UnitGuard("paco2_mmhg", "mmHg", 10, 150, (("kPa", MMHG_PER_KPA, 10.0, 150.0),)),
        UnitGuard("pao2_mmhg", "mmHg", 10, 700, (("kPa", MMHG_PER_KPA, 10.0, 700.0),)),
        UnitGuard("hco3_mmol_l", "mmol/L", 1, 60),
    ],
    "acid_base_solver": [
        UnitGuard("paco2_mmhg", "mmHg", 10, 150, (("kPa", MMHG_PER_KPA, 10.0, 150.0),)),
        UnitGuard("pao2_mmhg", "mmHg", 10, 700, (("kPa", MMHG_PER_KPA, 10.0, 700.0),)),
        UnitGuard("hco3_mmol_l", "mmol/L", 1, 60),
        UnitGuard("sodium_mmol_l", "mmol/L", 90, 200),
        UnitGuard("chloride_mmol_l", "mmol/L", 60, 160),
        UnitGuard("albumin_g_dl", "g/dL", 1, 6, (("g/L", 0.1, 1.0, 6.0),)),
    ],
    "ckd_epi_2021": [
        UnitGuard(
            "creatinine_mg_dl",
            "mg/dL",
            0.1,
            20,
            (("µmol/L", 1.0 / _CREATININE_MOLAR_MASS, 0.1, 20.0),),
        ),
        UnitGuard("age", "years", 18, 120),
    ],
    "cockcroft_gault": [
        UnitGuard(
            "creatinine_mg_dl",
            "mg/dL",
            0.1,
            20,
            (("µmol/L", 1.0 / _CREATININE_MOLAR_MASS, 0.1, 20.0),),
        ),
        UnitGuard("weight_kg", "kg", 20, 300, (("lb", KG_PER_LB, 20.0, 300.0),)),
    ],
    "dlco_severity": [
        UnitGuard("dlco_percent_predicted", "%", 1, 150),
    ],
    "six_mwt": [
        UnitGuard("distance_m", "m", 0, 1200, (("km", 1000.0, 0.0, 1200.0),)),
    ],
    "volume_doubling_time": [
        UnitGuard(
            "baseline_volume_mm3",
            "mm³",
            0.01,
            1_000_000,
            (("cm³", 1000.0, 0.01, 1_000_000.0),),
        ),
        UnitGuard(
            "followup_volume_mm3",
            "mm³",
            0.01,
            1_000_000,
            (("cm³", 1000.0, 0.01, 1_000_000.0),),
        ),
    ],
    "ct_cardiac_ratios": [
        UnitGuard("rv_diameter_mm", "mm", 1, 300, (("cm", 10.0, 1.0, 300.0),)),
        UnitGuard("lv_diameter_mm", "mm", 1, 300, (("cm", 10.0, 1.0, 300.0),)),
        UnitGuard("pa_diameter_mm", "mm", 1, 100, (("cm", 10.0, 1.0, 100.0),)),
        UnitGuard("aorta_diameter_mm", "mm", 1, 100, (("cm", 10.0, 1.0, 100.0),)),
    ],
    "smoking_history": [
        UnitGuard("cigarettes_per_day", "cigarettes/day", 1, 100),
        UnitGuard("years_smoking", "years", 0, 80),
    ],
    "cpap_adherence": [
        UnitGuard("ahi", "events/hour", 0, 200),
        UnitGuard("average_hours_per_night", "hours", 0, 24),
    ],
    "pbw_ardsnet": [
        UnitGuard("height_cm", "cm", 100, 220, (("in", CM_PER_INCH, 100.0, 220.0),)),
    ],
    "ardsnet_low_vt": [
        UnitGuard("pbw_kg", "kg", 30, 120, (("lb", KG_PER_LB, 30.0, 120.0),)),
    ],
    "ltot_bts": [
        UnitGuard(
            "pao2_kpa",
            "kPa",
            3,
            20,
            (("mmHg", 1.0 / MMHG_PER_KPA, 3.0, 20.0),),
        ),
    ],
    "ards_berlin": [
        UnitGuard(
            "pao2_mmhg",
            "mmHg",
            10,
            700,
            (("kPa", MMHG_PER_KPA, 10.0, 700.0),),
        ),
    ],
    "rox_index": [
        UnitGuard("spo2_percent", "%", 50, 100),
    ],
}


def check_unit(guard: UnitGuard, value: Any) -> None:
    """Refuse a value that cannot be a value of the unit it was entered in.

    Raises ``UnitError`` when the value is outside the plausible range
    of its own unit. The message names the unit and the range, and it
    gives the converted value when the number looks like it was entered
    in another unit.
    """
    number = _number(value)
    if number is None:
        return
    low, high = guard.canonical_range()
    if low <= number <= high:
        return

    alternative = guard.alternative_for(number)
    if alternative is not None:
        name, converted = alternative
        raise UnitError(
            f"{guard.parameter} is {number:g} {guard.unit}, outside the plausible "
            f"range {low:g} to {high:g} {guard.unit}. {number:g} looks like "
            f"{name}: {number:g} {name} is {converted:.2f} {guard.unit}. "
            f"Enter the value in {guard.unit}."
        )
    raise UnitError(
        f"{guard.parameter} is {number:g} {guard.unit}, outside the plausible "
        f"range {low:g} to {high:g} {guard.unit}. Check the unit and the value."
    )


def _number(value: Any) -> Optional[float]:
    """A finite number, or None when the value is not one."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


#: The spellings of the units a value may carry, in a lower case form.
_UNIT_ALIASES = {
    "mmhg": "mmHg",
    "mm hg": "mmHg",
    "kpa": "kPa",
    "umol/l": "µmol/L",
    "µmol/l": "µmol/L",
    "μmol/l": "µmol/L",
    "umol": "µmol/L",
    "µmol": "µmol/L",
    "mg/dl": "mg/dL",
    "g/dl": "g/dL",
    "g/l": "g/L",
    "lb": "lb",
    "lbs": "lb",
    "kg": "kg",
    "cm": "cm",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "cm3": "cm³",
    "cm³": "cm³",
    "mm3": "mm³",
    "mm³": "mm³",
    "m": "m",
    "km": "km",
    "%": "%",
    "fraction": "fraction",
}


def _unit_factors(guard: UnitGuard) -> List[Tuple[str, float]]:
    """The unit of the guard and its alternatives, with their factors."""
    factors = [(guard.unit, 1.0)]
    for name, factor, _low, _high in guard.alternatives:
        factors.append((name, factor))
    return factors


def normalise_value(guard: UnitGuard, value: Any) -> Any:
    """The value of an input, converted into the unit the rule expects.

    A value may **carry its unit**: ``"220 lb"``, ``"6.7 kPa"`` and
    ``"800 umol/L"`` are converted into the unit of the input. A value
    without a unit is left exactly as it is: the rule decides what a
    bare number means, and the guard checks whether it can be one.

    A unit mix-up that lands inside the plausible range cannot be found
    by a range check - a weight of 220 lb is a plausible weight in
    kilograms. Carrying the unit is the only way to tell the two apart,
    so the API, the importers and the form accept it.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    lowered = text.lower()
    # The longest spelling first, so that "umol/l" is not read as "l".
    for name, factor in sorted(
        _unit_factors(guard), key=lambda item: -len(item[0])
    ):
        for spelling, canonical in _UNIT_ALIASES.items():
            if canonical != name:
                continue
            for suffix in (f" {spelling}", f" {spelling.lower()}"):
                if not lowered.endswith(suffix):
                    continue
                head = text[: len(text) - len(suffix)].strip()
                number = _number(head)
                if number is None:
                    continue
                return number * factor
    return value


def normalise_inputs(score_id: str, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """Every input of an instrument, converted into the unit it expects."""
    guards = UNIT_GUARDS.get(score_id)
    if not guards:
        return dict(inputs)
    converted = dict(inputs)
    for guard in guards:
        if guard.parameter not in converted:
            continue
        converted[guard.parameter] = normalise_value(
            guard, converted[guard.parameter]
        )
    return converted


def check_units(score_id: str, inputs: Mapping[str, Any]) -> None:
    """Refuse every input of an instrument whose unit cannot be right.

    A value that was not measured is left alone: an absent value is
    absent, and the rule that needs it says so.
    """
    guards = UNIT_GUARDS.get(score_id)
    if not guards:
        return
    for guard in guards:
        if guard.parameter not in inputs:
            continue
        check_unit(guard, inputs[guard.parameter])
