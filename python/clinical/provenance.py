"""What produced this number, and what may be done with it later.

A score or a model output that informs care has to be reproducible.
Six months later, when somebody asks why the record says what it says,
the answer has to name the rule that was applied, the version of that
rule, the values that went in, and the weights that were loaded.  A
record that carries only the number cannot answer that question, and a
record that carries only the number is what turns a changed formula
into an unexplained difference between two visits.

This module makes that answer part of the record:

* **rule version**.  The published rule is a function in this
  repository, and the hash of its source is its version.  Change the
  formula and the hash changes, so the record of an earlier visit
  still says which formula produced its number.
* **weights**.  The hash of the weight file that was loaded.  Two
  machines with different weights and the same name are not the same
  model.
* **citation**.  The published source of the rule, with the version of
  the source when the source has one.
* **evidence**.  Whether the thing is arithmetic, a validated model, an
  experimental model or an architecture that was never trained.

The hashes are content addresses: the same rule gives the same hash on
every machine, and a changed rule gives a different one.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = [
    "RULE_VERSION",
    "rule_hash",
    "file_hash",
    "model_hash",
    "model_files",
    "weights_for_distribution",
    "blocked_weight_files",
    "score_provenance",
    "model_provenance",
    "fingerprint",
]

#: The version of the rules of this repository.  It changes when a
#: formula changes, and the change is written down in the history of
#: the repository.
RULE_VERSION = "0.4.0"

#: The models of the app, and the file of the weights of each.
_MODEL_FILES = {
    "breath": "breath_v1.onnx",
    "cxr": "cxr_classifier_v1.onnx",
    "spirometry": "spirometry_v1.onnx",
    "ct_emphysema": "ct_emphysema_v1.onnx",
    "ct_quant": "ct_quant_v2.onnx",
    "sleep_staging": "sleep_staging_v1.onnx",
    "adherence": "adherence_v1.onnx",
    "prognostication": "prognostication_v1.onnx",
    "fusion": "fusion_v1.onnx",
}


def model_files() -> Dict[str, str]:
    """The file of the weights of every model."""
    return dict(_MODEL_FILES)


def weights_for_distribution(distribution: str) -> List[str]:
    """The weight files a distribution may ship.

    A weight trained on a corpus that may not be redistributed carries
    that restriction into the binary that ships it.  A commercial build
    therefore does not carry it, and the file is not in the package at
    all: a panel that is blocked at run time but whose weights are in
    the installer is a licence breach waiting to be found.
    """
    from .evidence import commercial_blocked_panels

    blocked = set(commercial_blocked_panels(distribution))
    return [
        filename
        for panel, filename in sorted(_MODEL_FILES.items())
        if panel not in blocked
    ]


def blocked_weight_files(distribution: str) -> List[str]:
    """The weight files a distribution may **not** ship."""
    from .evidence import commercial_blocked_panels

    blocked = set(commercial_blocked_panels(distribution))
    return [
        filename
        for panel, filename in sorted(_MODEL_FILES.items())
        if panel in blocked
    ]


def _models_dir() -> Path:
    """The folder of the weights of the app."""
    return Path(__file__).resolve().parents[1] / "models"


def file_hash(path: Path) -> str:
    """The SHA-256 of a file, as ``sha256:<hex>``.

    An empty string when the file is not there: a missing weight file
    is a fact the record has to carry, not a reason to crash.
    """
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return f"sha256:{digest.hexdigest()}"
    except OSError:
        return ""


def rule_hash(score_id: str) -> str:
    """The hash of the source of a rule.

    The hash is of the **source** of the function and not of the
    function object, so it is the same on every machine and after every
    restart, and two rules that compute the same thing from different
    code have different hashes.
    """
    from .scores import _SPECS

    spec = _SPECS.get(score_id)
    if spec is None:
        return ""
    try:
        source = inspect.getsource(spec["compute"])
    except (OSError, TypeError):
        return ""
    digest = hashlib.sha256()
    digest.update(source.encode("utf-8"))
    # The version of the rules travels with the hash, so a record says
    # which release of the repository produced it.
    digest.update(RULE_VERSION.encode("utf-8"))
    return f"sha256:{digest.hexdigest()}"


def model_hash(model: str) -> str:
    """The hash of the weights of a model."""
    filename = _MODEL_FILES.get(model)
    if filename is None:
        return ""
    return file_hash(_models_dir() / filename)


def fingerprint() -> Dict[str, Any]:
    """What this build is, in one object.

    The version of the app, the version of the rules, the hash of the
    rule of every instrument and the hash of the weights of every
    model.  It is the answer to "what was this app?", and it goes
    into the export.
    """
    from .scores import registry

    return {
        "rule_version": RULE_VERSION,
        "rules": {
            spec["id"]: rule_hash(spec["id"])
            for spec in registry()
        },
        "models": {
            name: model_hash(name)
            for name in sorted(_MODEL_FILES)
        },
    }


def score_provenance(score_id: str, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The provenance of one computed score.

    The inputs are kept in the record of the score itself, and they
    are repeated here in their **converted** form, so that the record
    says what the rule actually read and not only what was typed.
    """
    from .evidence import INSTRUMENT_RIGHTS, panel_evidence
    from .scores import _SPECS
    from .units import normalise_inputs

    spec = _SPECS.get(score_id)
    if spec is None:
        return {}

    converted = normalise_inputs(score_id, inputs or {})
    rights = INSTRUMENT_RIGHTS.get(score_id)

    provenance: Dict[str, Any] = {
        "kind": "published_rule",
        "score_id": score_id,
        "rule_version": RULE_VERSION,
        "rule_hash": rule_hash(score_id),
        "citation": spec.get("citation", ""),
        "inputs_read": converted,
    }
    if rights:
        provenance["rights"] = dict(rights)
    return provenance


def model_provenance(model: str, model_file: Optional[str] = None) -> Dict[str, Any]:
    """The provenance of one model output."""
    from .evidence import panel_evidence

    evidence = panel_evidence(model)
    provenance: Dict[str, Any] = {
        "kind": evidence.level,
        "model": model,
        "weights": model_hash(model),
        "licence": evidence.licence,
        "validation": evidence.validation,
        "limitations": list(evidence.limitations),
    }
    if model_file:
        provenance["weights"] = file_hash(Path(model_file))
    return provenance
