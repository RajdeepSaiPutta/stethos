"""The constants of the inhaler adherence models, without the torch runtime.

The sidecar needs the event names and the clinical flow bands; the
sidecar does not need the torch runtime, and the model architectures in
:mod:`plugins.adherence.model` import it. The constants therefore live
here, and the model module imports them from here, so the two can never
drift apart.
"""

from __future__ import annotations

__all__ = [
    "EVENT_NAMES",
    "EVENT_INDEX",
    "NUM_EVENTS",
    "TECHNIQUE_BANDS",
]

#: The events the model recognises, in prediction order.
EVENT_NAMES = ["background", "activation", "inhalation", "exhalation"]
EVENT_INDEX = {name: i for i, name in enumerate(EVENT_NAMES)}
NUM_EVENTS = len(EVENT_NAMES)

#: Clinical inspiratory-flow bands for a dry-powder inhaler (L/min).
TECHNIQUE_BANDS = (
    ("inadequate", 0.0, 35.0),
    ("acceptable", 35.0, 60.0),
    ("optimal", 60.0, float("inf")),
)
