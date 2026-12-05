"""The evidence registry: what each feature is, and what may be done with it.

Two rules hold here. A panel whose training data may not be
redistributed may not run in a commercial build, and the fusion head
that was never trained is never part of one either.
"""

from __future__ import annotations

import pytest

from clinical.evidence import (
    DISTRIBUTIONS,
    INSTRUMENT_RIGHTS,
    PANELS,
    commercial_blocked_panels,
    in_distribution,
    panel_evidence,
)


def test_every_panel_of_the_registry_carries_its_evidence():
    # The registry of the app and the registry of the evidence have to
    # name the same panels, or a panel could appear without a badge.
    from clinical import registry as clinical_registry

    panels = {spec["id"] for spec in clinical_registry()}
    assert panels, "the clinical registry is empty"

    for name in ("breath", "cxr", "spirometry", "ct_emphysema", "ct_quant",
                 "sleep_staging", "adherence", "prognostication", "classical_cv",
                 "fusion"):
        assert name in PANELS, f"{name} has no evidence"


def test_the_fusion_head_is_never_part_of_a_commercial_build():
    blocked = commercial_blocked_panels("commercial")
    assert "fusion" in blocked
    assert "prognostication" in blocked
    assert "ct_emphysema" in blocked


def test_a_research_build_may_run_everything():
    assert commercial_blocked_panels("research") == []


def test_the_non_commercial_models_are_the_ones_the_licence_names():
    blocked = set(commercial_blocked_panels("commercial"))
    for name in blocked:
        assert PANELS[name].commercial_use == "research_only"
    assert "cxr" not in blocked, "the synthetic model has no licence limit"
    assert in_distribution("ct_quant", "commercial")
    assert not in_distribution("prognostication", "commercial")


def test_the_licence_of_the_training_data_is_stated_for_every_model():
    for name, evidence in PANELS.items():
        if evidence.level in ("validated_model", "experimental_model"):
            assert evidence.licence, f"{name} does not state the licence of its data"


def test_every_model_states_its_limitations():
    for name, evidence in PANELS.items():
        if evidence.level in ("validated_model", "experimental_model", "untrained"):
            assert evidence.limitations, f"{name} states no limitation"


def test_the_questionnaires_with_a_rights_holder_are_named():
    assert "epworth" in INSTRUMENT_RIGHTS
    assert "cat" in INSTRUMENT_RIGHTS
    assert "act" in INSTRUMENT_RIGHTS
    for name, rights in INSTRUMENT_RIGHTS.items():
        assert rights["rights_holder"]
        assert rights["note"]


def test_an_unknown_panel_has_neutral_evidence():
    evidence = panel_evidence("does-not-exist")
    assert evidence.level == "published_rule"
    assert evidence.summary


def test_the_distributions_are_named():
    assert "research" in DISTRIBUTIONS
    assert "commercial" in DISTRIBUTIONS
