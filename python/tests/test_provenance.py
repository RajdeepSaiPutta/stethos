"""The provenance of a number: what produced it, and what may be checked.

A score that informs care has to be reproducible.  The record of a
score therefore carries the rule that computed it, the hash of the
source of that rule, the citation and the values the rule actually
read after the units were converted.

The hash is a content address: the same rule gives the same hash on
every machine, and a changed formula gives a different one.  A record
from before a change and a record from after it then differ in the
hash, and the difference is visible instead of being a mystery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest

from clinical.provenance import (
    RULE_VERSION,
    file_hash,
    fingerprint,
    model_hash,
    rule_hash,
    score_provenance,
)
from clinical.scores import registry


def test_every_rule_has_a_hash():
    for spec in registry():
        digest = rule_hash(spec["id"])
        assert digest.startswith("sha256:"), f"{spec['id']} has no hash"
        assert len(digest) == len("sha256:") + 64


def test_the_hash_of_a_rule_is_the_same_the_second_time():
    assert rule_hash("curb65") == rule_hash("curb65")


def test_two_rules_that_share_the_implementation_share_the_hash():
    """The hash names the **code**, not the instrument.

    Two instruments that are computed by the same function have the
    same hash, and that is the truth: the same code produced both
    numbers.  The record still tells them apart, because it carries
    the identifier of the instrument and the inputs that were read.
    """
    from clinical.scores import _SPECS

    by_function: Dict[str, List[str]] = {}
    for score_id, spec in _SPECS.items():
        by_function.setdefault(spec["compute"].__name__, []).append(score_id)

    shared = [names for names in by_function.values() if len(names) > 1]
    assert shared, "no two instruments share an implementation, which is unlikely"

    for names in shared:
        hashes = {rule_hash(name) for name in names}
        assert len(hashes) == 1, f"{names} share an implementation but not a hash"


def test_two_rules_with_different_implementations_do_not_share_a_hash():
    from clinical.scores import _SPECS

    by_function: Dict[str, List[str]] = {}
    for score_id, spec in _SPECS.items():
        by_function.setdefault(spec["compute"].__name__, []).append(score_id)

    digests = {
        rule_hash(names[0]) for names in by_function.values()
    }
    assert len(digests) == len(by_function), "two implementations share a hash"


def test_an_unknown_rule_has_no_hash():
    assert rule_hash("does-not-exist") == ""


def test_the_provenance_of_a_score_carries_the_rule_and_its_source():
    provenance = score_provenance(
        "curb65",
        {
            "confusion": False,
            "urea_gt_7": False,
            "rr_ge_30": False,
            "hypotension": False,
            "age_ge_65": True,
        },
    )
    assert provenance["kind"] == "published_rule"
    assert provenance["score_id"] == "curb65"
    assert provenance["rule_hash"].startswith("sha256:")
    assert provenance["rule_version"] == RULE_VERSION
    assert provenance["citation"], "the provenance carries no citation"
    assert provenance["inputs_read"]["age_ge_65"] is True


def test_the_provenance_records_the_values_the_rule_read():
    """A value that carries its unit is recorded in the unit of the rule."""
    provenance = score_provenance(
        "ckd_epi_2021",
        {"age": 68, "sex": "male", "creatinine_mg_dl": "800 umol/L"},
    )
    read = provenance["inputs_read"]["creatinine_mg_dl"]
    assert isinstance(read, float)
    assert read == pytest.approx(9.05, abs=0.01)


def test_the_fingerprint_names_the_build():
    build = fingerprint()
    assert build["rule_version"] == RULE_VERSION
    assert len(build["rules"]) == len(registry())
    assert "breath" in build["models"]
    assert "fusion" in build["models"]


def test_a_missing_file_has_no_hash():
    assert file_hash(Path(__file__).parent / "there-is-no-such-file.onnx") == ""


def test_the_hash_of_a_file_is_the_hash_of_its_content(tmp_path):
    path = tmp_path / "weights.onnx"
    path.write_bytes(b"the weights")
    digest = file_hash(path)
    assert digest.startswith("sha256:")
    path.write_bytes(b"other weights")
    assert file_hash(path) != digest


def test_a_model_that_does_not_exist_has_no_hash():
    assert model_hash("does-not-exist") == ""
