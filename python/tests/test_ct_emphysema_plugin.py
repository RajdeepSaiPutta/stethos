"""End-to-end tests for the CT emphysema sidecar plugin.

These run against the exported ONNX model when it is installed and are
skipped otherwise, so the suite stays green on a fresh clone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base.model_manager import ModelManager  # noqa: E402
from plugins.ct_emphysema.plugin import (  # noqa: E402
    PATTERN_NAMES,
    CTEmphysemaPlugin,
    preprocess_slice,
    register_ct_emphysema_plugin,
)

import real_data  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "ct_emphysema_v1.onnx"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="ct_emphysema_v1.onnx is not installed"
)


def _slice() -> Path:
    """A real emphysema slice: the corpus, or the slice in the repository."""
    path = real_data.emphysema_slice()
    if path is None:
        pytest.skip(
            "no real emphysema slice: neither the corpus nor test-data/ct/emphysema"
        )
    return path


def test_preprocess_produces_the_expected_tensor():
    from plugins.ct_emphysema.plugin import load_slice

    volume = load_slice(str(_slice()))
    prepared = preprocess_slice(volume)
    assert prepared.shape == (1, 1, 224, 224)
    assert prepared.dtype == np.float32
    assert 0.0 <= float(prepared.min()) and float(prepared.max()) <= 1.0


def test_preprocess_handles_padding_values():
    volume = np.full((64, 64), -3024, dtype=np.float32)
    volume[20:40, 20:40] = -800.0
    prepared = preprocess_slice(volume)
    assert prepared.shape == (1, 1, 224, 224)
    assert np.isfinite(prepared).all()


@requires_model
def test_plugin_runs_inference():
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = CTEmphysemaPlugin(model_key="ct_emphysema_v1", model_manager=manager)
    plugin.load_model()

    output = plugin.run_inference(
        InferenceInput(modality="ct_emphysema", data_path=str(_slice()))
    )
    assert output.success, output.error
    assert output.results["pattern"] in PATTERN_NAMES
    assert 0.0 <= output.results["confidence"] <= 1.0
    assert 0.0 <= output.results["severity"] <= 5.0
    assert sum(output.results["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)


@requires_model
def test_plugin_is_registered():
    from plugins.base import registry

    plugin = register_ct_emphysema_plugin(model_key="ct_emphysema_v1")
    assert plugin is not None
    assert registry.get("ct_emphysema") is plugin
    assert plugin.metadata.name == "ct_emphysema"
