"""How a lung function measurement changes over time.

The ERS/ATS technical standard of 2022 on the interpretation of lung
function tests says that there are **limited data to support a single
recommendation** for the reproducibility of a test, and it points at two
approaches: the conditional change score for children and the **FEV1Q**
index for adults.

    from clinical.pft_change import change

    change(current_l=1.55, previous_l=1.70, sex="male")

FEV1Q is the measured FEV1 in litres divided by the sex-specific first
percentile of the FEV1 of adults with lung disease: 0.5 L for men and
0.4 L for women.  The standard says that FEV1Q should stay stable over
a short interval or over a year, and that a change in it may point to a
precipitous change in the lung function.

What this module does **not** do
--------------------------------

It does not say whether a change is *significant*.  The standard has no
number for that in adults: an absolute change of 100 mL or of 10 % "has
historically been used", but the standard says that these limits were
derived from population data in healthy people and do not generalise to
an individual with a disease.  The workstation therefore reports the
change and its direction, and the interpretation stays with the
clinician.

The old answer of the workstation was a word - "declining", "improving"
or "stable" - from a threshold of five per cent that no standard
publishes.  It called the first visit of a patient "stable", and it
compared two patients when the sidecar was asked about the second one.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = [
    "FEV1Q_CITATION",
    "FEV1Q_FIRST_PERCENTILE_L",
    "fev1q",
    "change",
]


#: The reference of the rule this module implements.
FEV1Q_CITATION = (
    "Stanojevic S, Kaminsky DA, Miller MR, et al. ERS/ATS technical standard on "
    "interpretive strategies for routine lung function tests. Eur Respir J. "
    "2022;60(1):2101499. (Box 3: the FEV1Q index; see also the section "
    "'Natural changes in lung function over time'.)"
)

#: The first percentile of the FEV1 of adults with lung disease, in
#: litre: 0.5 L for men and 0.4 L for women (Box 3 of the standard).
FEV1Q_FIRST_PERCENTILE_L = {"male": 0.5, "female": 0.4}


def _sex_code(sex: Any) -> Optional[str]:
    """The sex as the standard names it, or None when it is not known.

    A patient whose sex the record does not hold has no FEV1Q: the
    denominator of the index is different for men and women, and
    guessing it would put a wrong number under the name of a rule.
    """
    text = str(sex or "").strip().lower()
    if text in ("male", "m", "man", "1"):
        return "male"
    if text in ("female", "f", "woman", "2"):
        return "female"
    return None


def _number(value: Any) -> Optional[float]:
    """A finite float, or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def fev1q(fev1_l: Any, sex: Any) -> Optional[float]:
    """The FEV1Q of a measured FEV1, or None when it cannot be computed.

    The index is the measured FEV1 in litre divided by the first
    percentile of the FEV1 of adults with lung disease for that sex.
    """
    value = _number(fev1_l)
    code = _sex_code(sex)
    if value is None or code is None or value <= 0:
        return None
    return value / FEV1Q_FIRST_PERCENTILE_L[code]


def change(
    current_l: Any, previous_l: Any, sex: Any
) -> Dict[str, Any]:
    """The change between two measured FEV1 values.

    The answer holds the two FEV1Q values, the change in litre and in
    per cent, and the direction of the change.  Every number that is
    missing stays missing: a value that was not measured is absent, not
    zero, and a trend without a previous measurement is no trend.
    """
    current = _number(current_l)
    previous = _number(previous_l)
    code = _sex_code(sex)

    current_q = fev1q(current, code) if current is not None else None
    previous_q = fev1q(previous, code) if previous is not None else None

    change_l = None
    change_percent = None
    direction = None
    if current is not None and previous is not None:
        change_l = current - previous
        if previous != 0:
            change_percent = change_l / previous * 100.0
        if change_l < 0:
            direction = "fell"
        elif change_l > 0:
            direction = "rose"
        else:
            direction = "unchanged"

    return {
        "fev1q_current": current_q,
        "fev1q_previous": previous_q,
        "fev1q_change": (
            current_q - previous_q
            if current_q is not None and previous_q is not None
            else None
        ),
        "change_l": change_l,
        "change_percent": change_percent,
        "direction": direction,
        "citation": FEV1Q_CITATION,
    }
