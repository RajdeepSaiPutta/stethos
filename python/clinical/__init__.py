"""Clinical decision support for Stethos.

A pulmonologist spends a large part of a consultation computing a score
that is already defined by a published rule: CURB-65, BODE, GOLD, the
GAP index, the Wells score, an arterial blood gas. Those rules are
**deterministic**: the same inputs give the same number, with no model
and no training data involved. They belong in the workstation for the
same reason a ruler belongs on the desk.

This package is that calculator. Every score is a pure function of its
inputs, carries the published citation, and returns the points of every
component so the reader can check the arithmetic. Nothing here is a
model, and nothing here makes a treatment decision: a score reports the
band its authors published, and the clinician decides what to do with
it.

The registry is also the description of the form the app draws, so the
front end does not hard-code a second copy of the inputs.
"""

from .scores import (
    CATEGORIES,
    SCORE_IDS,
    compute,
    registry,
    score_spec,
)

__all__ = [
    "CATEGORIES",
    "SCORE_IDS",
    "compute",
    "registry",
    "score_spec",
]
