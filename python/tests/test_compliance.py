"""The licence of every corpus, and the regulatory position of every feature.

The two registries are read by a test that checks them against the
model cards and against the registry of the evidence, so that the
documents cannot drift away from the weights that ship.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from clinical.evidence import INSTRUMENT_RIGHTS, PANELS  # noqa: E402
from compliance import licences, regulatory  # noqa: E402

MODEL_CARDS = REPO_ROOT / "MODEL_CARDS.md"
EVIDENCE = REPO_ROOT / "python" / "clinical" / "evidence.py"


# -- the licence registry ---------------------------------------------------


def test_every_dataset_of_the_repository_has_a_record():
    """The corpora the models were trained on are all written down."""
    known = {item.id for item in licences.datasets()}
    assert known, "the licence registry holds no corpus"
    for expected in (
        "sprsound",
        "emphysema_db",
        "nsclc_radiomics",
        "sleep_edfx",
        "dpi_watch",
        "inhaler_flow",
        "totalsegmentator",
        "covid_ct",
    ):
        assert expected in known, f"the corpus {expected} has no licence record"


def test_every_record_names_a_source_and_a_licence():
    for item in licences.records():
        assert item.source, f"{item.id} names no source"
        assert item.licence, f"{item.id} names no licence"
        assert item.action, f"{item.id} names no action"


def test_a_record_that_may_not_be_redistributed_says_so():
    """A corpus that may not be redistributed may not be marked permitted."""
    for item in licences.datasets():
        if item.commercial_use == "research_only":
            assert item.redistribution in ("not_permitted", "research_only"), (
                f"{item.id} may not be sold but may be shipped"
            )


def test_a_form_that_needs_a_permission_is_not_redistributable():
    for item in licences.questionnaires():
        assert item.commercial_use == "requires_permission"
        assert item.redistribution == "not_permitted"


def test_the_rights_holder_of_every_form_is_named():
    """The rights of the three shipped forms are named in the evidence too."""
    for instrument in ("epworth", "cat", "act"):
        assert instrument in INSTRUMENT_RIGHTS
        assert licences.permission_required(), "no form needs a licence"


def test_the_commercial_build_blocks_the_corpora_it_may_not_ship():
    blocked = licences.redistribution_blocked("commercial")
    assert "emphysema_db" in blocked
    assert "nsclc_radiomics" in blocked
    assert "epworth_form" in blocked
    assert "sprsound" not in blocked
    assert "totalsegmentator" not in blocked


def test_the_research_build_ships_everything():
    assert licences.redistribution_blocked("research") == []


def test_the_release_checklist_names_the_blockers():
    blockers = licences.commercial_release_blockers()
    identifiers = {item["id"] for item in blockers}
    assert "emphysema_db" in identifiers
    assert "nsclc_radiomics" in identifiers
    assert "epworth_form" in identifiers
    for item in blockers:
        assert item["reason"]
        assert item["action"]


def test_the_notice_names_every_corpus_that_trained_a_shipped_weight():
    notice = licences.notice_text()
    for item in licences.datasets():
        if item.models:
            assert item.name in notice, f"{item.name} is not in the notice"
            assert item.licence_text in notice, (
                f"the licence of {item.name} is not in the notice"
            )


def test_the_notice_names_the_forms():
    notice = licences.notice_text()
    for item in licences.questionnaires():
        assert item.name in notice


# -- the licences and the model cards ---------------------------------------


def _card_licences() -> dict:
    """The licence of every model, read out of the model cards."""
    if not MODEL_CARDS.exists():
        pytest.skip("the model cards are not in the repository")
    text = MODEL_CARDS.read_text(encoding="utf-8")
    found = {}
    for block in text.split("## `")[1:]:
        name = block.split("`")[0]
        match = re.search(r"^- licence: (.+)$", block, re.MULTILINE)
        if match:
            found[name] = match.group(1).strip()
    return found


#: The panel a model belongs to.  The names of the models carry the
#: version of the weights, and two models belong to one panel.
def _panel_of(model: str) -> str:
    if model.startswith("cxr_"):
        return "cxr"
    if model.startswith("adherence"):
        return "adherence"
    return re.sub(r"_v\d+$", "", model)


def _licence_of_panel(panel: str):
    """Every record of the registry that speaks about a panel."""
    return [item for item in licences.records() if panel in item.panels]


def _licence_of_model(model: str):
    """The record of the registry that speaks about a weight."""
    for item in licences.records():
        if model in item.models:
            return item
    return None


def test_the_licence_of_the_model_cards_is_a_licence_the_registry_knows():
    """The cards and the registry may not name different licences."""
    known = {item.licence for item in licences.records()}
    for model, stated in _card_licences().items():
        assert stated in known, (
            f"the card of {model} names the licence {stated!r}, which the "
            f"registry does not hold"
        )


def test_every_model_card_names_the_licence_of_its_own_corpus():
    """The exact licence of the corpus the weight was trained on."""
    for model, stated in _card_licences().items():
        item = _licence_of_model(model)
        if item is None:
            continue
        assert stated == item.licence, (
            f"the card of {model} says {stated!r} and the corpus {item.name} "
            f"is {item.licence!r}"
        )


def test_every_shipped_weight_is_accounted_for_in_the_registry():
    """A weight that ships says what it was trained on."""
    for model in _card_licences():
        assert _licence_of_model(model) is not None, (
            f"{model} ships and no record of the registry says what it was "
            f"trained on"
        )


def test_every_panel_of_the_evidence_has_a_corpus_in_the_registry():
    """A panel whose weights ship has to say what it was trained on."""
    for name, evidence in PANELS.items():
        if evidence.level in ("published_rule", "untrained"):
            continue
        assert evidence.licence, f"{name} names no licence"
        items = _licence_of_panel(name)
        assert items, (
            f"{name} says its training data is {evidence.licence!r}, and no "
            f"record of the registry speaks about that panel"
        )
        stated = {part.strip() for part in evidence.licence.split(";")}
        for item in items:
            assert item.licence in stated, (
                f"{name} says {evidence.licence!r} and the corpus "
                f"{item.name} is {item.licence!r}"
            )


def test_the_corpora_that_may_not_be_sold_are_the_panels_a_commercial_build_blocks():
    from clinical.evidence import commercial_blocked_panels

    blocked_panels = set(commercial_blocked_panels("commercial"))
    for item in licences.datasets():
        if item.commercial_use == "research_only":
            assert set(item.panels) & blocked_panels, (
                f"{item.id} may not be sold, but its panel runs in a "
                f"commercial build"
            )


# -- the regulatory registry ------------------------------------------------


def test_every_feature_has_a_position():
    for item in regulatory.records():
        assert item.basis, f"{item.id} gives no basis"
        assert item.fda, f"{item.id} gives no path in the United States"
        assert item.eu, f"{item.id} gives no path in the European Union"
        assert item.cdsco, f"{item.id} gives no path in India"
        assert item.status, f"{item.id} gives no status"


def test_the_calculators_and_the_workflow_are_not_devices():
    assert "clinical_instruments" in regulatory.non_device_features()
    assert "workflow" in regulatory.non_device_features()


def test_every_reader_of_an_image_or_a_signal_is_a_device():
    for panel in ("breath", "cxr", "spirometry", "ct_emphysema", "ct_quant",
                  "sleep_staging", "adherence", "prognostication", "classical_cv"):
        assert panel in regulatory.device_features(), (
            f"{panel} reads an image or a signal and has to be a device"
        )


def test_nothing_claims_to_be_cleared():
    """The status of every feature says what it is, and none says cleared."""
    for item in regulatory.records():
        assert "cleared" not in item.status.lower() or "not cleared" in item.status.lower()


def test_the_fusion_head_is_research_only():
    assert regulatory.record("fusion").classification == "research_only"


def test_the_summary_counts_the_features():
    counts = regulatory.summary()
    assert counts["features"] == len(regulatory.records())
    assert counts["device"] >= 9
    assert counts["non_device"] >= 2
    assert "not legal advice" in counts["disclaimer"]


def test_an_unknown_feature_is_not_allowed_to_ship():
    unknown = regulatory.record("there-is-no-such-feature")
    assert unknown.classification == "research_only"
    assert "may not ship" in unknown.status
