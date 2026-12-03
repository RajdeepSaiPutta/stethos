"""The description a plugin shows in the list of installed models.

The view of the installed models lists every plugin of the machine.  A
plugin that **loads** is a plugin that runs; it is not a model that was
validated, and the description is the one place where the model gets to
say what it is.  These tests hold the descriptions to the same standard
as the panels and the exports: a description may not claim a clinical
result that the model cannot produce.

    cd python && python3 -m pytest -q tests/test_plugin_descriptions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _descriptions() -> dict[str, str]:
    """The metadata of every plugin class, by name."""
    from plugins.adherence.plugin import AdherencePlugin
    from plugins.breath import BreathPlugin
    from plugins.classical_cv.plugin import ClassicalCVPlugin
    from plugins.ct_emphysema.plugin import CTEmphysemaPlugin
    from plugins.ct_quant.plugin import CTQuantPlugin
    from plugins.cxr import CXRPlugin
    from plugins.fusion import FusionPlugin
    from plugins.prognostication.plugin import PrognosticationPlugin
    from plugins.sleep_staging.plugin import SleepStagingPlugin
    from plugins.spirometry import SpirometryPlugin

    classes = [
        BreathPlugin,
        CXRPlugin,
        SpirometryPlugin,
        CTEmphysemaPlugin,
        CTQuantPlugin,
        SleepStagingPlugin,
        AdherencePlugin,
        PrognosticationPlugin,
        FusionPlugin,
        ClassicalCVPlugin,
    ]
    return {cls().metadata.name: cls().metadata.description for cls in classes}


def test_every_plugin_describes_itself():
    for name, description in _descriptions().items():
        assert isinstance(description, str) and len(description) > 20, name


def test_the_inhaler_description_does_not_claim_a_dose_was_taken():
    """The model hears sounds; it cannot tell whether the drug was inhaled.

    A description that said it "reports whether a dose was taken"
    claims a reading of the patient that the recording cannot support.
    """
    description = _descriptions()["adherence"]
    assert "dose was taken" not in description, description
    assert "cannot tell whether the drug was inhaled" in description, description
    assert "sounds" in description, description


def test_the_survival_description_names_the_weak_validation():
    """The Cox model ranks patients only moderately well; it says so."""
    description = _descriptions()["prognostication"]
    assert "research estimate" in description, description
    assert "C-index" in description, description
    assert "not a validated prognostic model" in description, description


def test_the_fusion_description_says_the_head_was_never_trained():
    description = _descriptions()["fusion"]
    assert "never trained" in description, description


@pytest.mark.parametrize(
    "name, phrase",
    [
        ("breath", "paediatric"),
        ("cxr", "synthetic"),
        ("spirometry", "synthetic"),
    ],
)
def test_a_model_that_carries_no_clinical_validation_says_so(name, phrase):
    description = _descriptions()[name]
    assert phrase in description, description
    assert (
        "not clinically validated" in description
        or "no clinical validation" in description
        or "have never seen a patient" in description
    ), description
