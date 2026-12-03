"""Tests for the honesty of the fusion head.

The shipped fusion head was **never trained**: it carries the initial
weights of its architecture.  It used to be presented as a "Multimodal
Risk Assessment" - with a risk level, five probabilities, four
per-modality contributions and a sentence that read "urgent clinical
evaluation recommended" - even though none of those numbers says
anything about the patient.

The project rule is that a model which cannot answer must not print a
number.  These tests hold the head to that rule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base import FusionInput, InferenceOutput  # noqa: E402
from plugins.base.model_manager import ModelManager  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "fusion_v1.onnx"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="fusion_v1.onnx is not installed"
)


def _modalities() -> dict:
    """Two analysed modalities, as the front end sends them."""
    return {
        "breath": InferenceOutput(
            modality="breath",
            success=True,
            results={
                "prediction": "wheeze",
                "probabilities": {"normal": 0.1, "wheeze": 0.7, "crackle": 0.2},
            },
        ),
        "spirometry": InferenceOutput(
            modality="spirometry",
            success=True,
            results={
                "pattern": "obstructive",
                "predicted_values": {"fev1_l": 1.8, "fvc_l": 3.0},
            },
        ),
    }


# -- the metadata -----------------------------------------------------------


def test_the_card_does_not_claim_a_training_run():
    """The card must not say the head was trained on synthetic data."""
    metadata = json.loads((MODEL_DIR / "fusion_v1.json").read_text())

    training = metadata["training"]
    assert "synthetic" not in training["dataset"].lower()
    assert "never trained" in training["dataset"].lower()
    assert "synthetic" not in training["split"].lower()

    reason = metadata["clinical_validation"]["reason"].lower()
    assert "never trained" in reason
    assert "synthetic" not in reason


def test_the_card_says_the_head_produces_no_finding():
    metadata = json.loads((MODEL_DIR / "fusion_v1.json").read_text())
    assert metadata["produces_finding"] is False
    assert "never trained" in " ".join(metadata["limitations"]).lower()


# -- the plugin -------------------------------------------------------------


@requires_model
def test_the_plugin_reports_no_finding():
    """The plugin must not report a risk level, a probability or a band."""
    from plugins.fusion import FusionPlugin

    plugin = FusionPlugin(model_key="fusion_v1", model_manager=ModelManager(MODEL_DIR))
    plugin.load_model()

    output = plugin.run_fusion(FusionInput(modalities=_modalities()))

    assert output.success, output.error
    # the request was served
    assert output.available is False
    assert output.reason
    assert "never trained" in output.reason.lower()

    # and no number that could be read as a finding
    assert output.fused_results == {}
    assert output.modality_contributions == {}
    # The confidence is absent: a head that was never trained has no
    # confidence, and a confidence of zero is a statement about it.
    assert output.confidence is None
    assert "risk_level" not in output.fused_results
    assert "risk_probabilities" not in output.fused_results
    assert "risk_score" not in output.fused_results


@requires_model
def test_the_explanation_does_not_recommend_an_action():
    """An untrained network must never produce clinical advice."""
    from plugins.fusion import FusionPlugin

    plugin = FusionPlugin(model_key="fusion_v1", model_manager=ModelManager(MODEL_DIR))
    plugin.load_model()

    output = plugin.run_fusion(FusionInput(modalities=_modalities()))
    explanation = (output.explanation or "").lower()

    assert "urgent" not in explanation
    assert "recommended" not in explanation
    assert "no fusion finding" in explanation


@requires_model
def test_the_graph_still_runs_so_that_the_workstation_path_stays_exercised():
    """The graph is shipped for the workstation; it must still work."""
    from plugins.fusion import FusionPlugin

    manager = ModelManager(MODEL_DIR)
    plugin = FusionPlugin(model_key="fusion_v1", model_manager=manager)
    plugin.load_model()

    output = plugin.run_fusion(FusionInput(modalities=_modalities()))
    assert output.success

    # the graph itself is unchanged and still answers
    import numpy as np

    session = manager.get("fusion_v1")
    result = session.run(
        None,
        {
            "breath": np.zeros((1, 1, 4), dtype=np.float32),
            "cxr": np.zeros((1, 1, 14), dtype=np.float32),
            "spirometry": np.zeros((1, 1, 11), dtype=np.float32),
            "clinical": np.zeros((1, 1, 20), dtype=np.float32),
            "present": np.asarray([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32),
        },
    )
    assert result[0].shape[-1] == 5
