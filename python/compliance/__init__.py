"""The licence and the regulatory position of the project, as data.

Two registries:

* ``licences`` says what may be shipped, what may be sold and what has
  to be named in the notice of a package.
* ``regulatory`` says what each feature is in the eyes of a regulator
  in the United States, in the European Union and in India.

Both are read by the API, by the build and by the release checklist, so
that the documents and the binary cannot say different things.
"""

from __future__ import annotations

from compliance.licences import (  # noqa: F401
    LICENCES,
    LicenceRecord,
    attribution_required,
    commercial_release_blockers,
    datasets,
    notice_text,
    permission_required,
    questionnaires,
    record,
    records,
    redistribution_blocked,
)
from compliance.regulatory import (  # noqa: F401
    FEATURES,
    RegulatoryRecord,
    device_features,
    non_device_features,
    summary,
)

__all__ = [
    "LICENCES",
    "LicenceRecord",
    "FEATURES",
    "RegulatoryRecord",
    "attribution_required",
    "commercial_release_blockers",
    "datasets",
    "device_features",
    "non_device_features",
    "notice_text",
    "permission_required",
    "questionnaires",
    "record",
    "records",
    "redistribution_blocked",
    "summary",
]
