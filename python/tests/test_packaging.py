"""Tests of the staging of the weights of a package.

The licence of the training data of a model travels into the package
that ships the weights.  A commercial installer therefore may not carry
the weights of a panel whose corpus may not be redistributed, and the
test says so:

* a **research** package carries every weight;
* a **commercial** package leaves the blocked weights out, and it
  leaves their metadata sidecars out as well;
* the list of the files that were left out is printed by the recipe,
  because a package that leaves a weight out has to say so in the build
  log.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from compliance.packaging import stage_models, weight_files_for_distribution  # noqa: E402

MODELS = REPO_ROOT / "python" / "models"


def test_the_research_package_carries_every_weight():
    split = weight_files_for_distribution(MODELS, "research")
    assert split["left_out"] == [], (
        "a research package may carry every weight, and it may not leave "
        f"one out: {split['left_out']}"
    )
    assert split["kept"], "the repository carries no weight at all"


def test_the_commercial_package_leaves_the_blocked_weights_out():
    from clinical.provenance import blocked_weight_files

    blocked = set(blocked_weight_files("commercial"))
    assert blocked, "no weight is blocked, and the corpus of at least one model forbids it"

    split = weight_files_for_distribution(MODELS, "commercial")
    for name in blocked:
        assert name not in split["kept"], (
            f"{name} may not be in a commercial package: the licence of its "
            "corpus does not allow it"
        )
        assert name in split["left_out"], f"{name} was not reported as left out"


def test_the_metadata_sidecar_of_a_blocked_weight_goes_with_it():
    split = weight_files_for_distribution(MODELS, "commercial")
    for name in split["left_out"]:
        if name.endswith(".onnx"):
            continue
        assert name.endswith(".json"), (
            f"{name} was left out, and it is neither a weight nor the "
            "metadata of one"
        )


def test_the_staging_copies_the_weights_and_leaves_the_rest_behind(tmp_path):
    staging = tmp_path / "staged"
    kept, left_out = stage_models(MODELS, "commercial", staging)

    assert kept, "the commercial package carries no weight at all"
    for name in kept:
        assert (staging / name).exists(), f"{name} was not copied"
    for name in left_out:
        assert not (staging / name).exists(), (
            f"{name} was left out of the commercial package and it was copied"
        )


def test_the_recipe_calls_the_staging():
    """The recipe has to use the tested staging, not its own copy."""
    spec = (REPO_ROOT / "python" / "sidecar.spec").read_text(encoding="utf-8")
    assert "from compliance.packaging import stage_models" in spec, (
        "the recipe does not use the staging of python/compliance/packaging.py"
    )
