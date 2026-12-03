"""End-to-end tests for the sleep staging sidecar plugin.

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
from plugins.sleep_staging.plugin import (  # noqa: E402
    EPOCH_SAMPLES,
    STAGE_NAMES,
    SleepStagingPlugin,
    read_edf_epochs,
    register_sleep_staging_plugin,
    summarise,
)

import real_data  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "sleep_staging_v1.onnx"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="sleep_staging_v1.onnx is not installed"
)


def _recording() -> Path:
    """A real PSG recording: the corpus, or the slice in the repository."""
    path = real_data.sleep_recording()
    if path is None:
        pytest.skip(
            "no real PSG recording: neither the corpus nor test-data/sleep"
        )
    return path


def test_summary_math():
    stages = ["W", "N1", "N2", "N3", "REM"] * 2
    summary = summarise(stages)
    assert summary["epochs"] == 10
    assert summary["total_sleep_time_minutes"] == pytest.approx(8 * 0.5)
    assert summary["sleep_efficiency_percent"] == pytest.approx(80.0)
    assert summary["stage_minutes"]["W"] == pytest.approx(2 * 0.5)


def test_a_recording_without_an_epoch_has_no_share():
    """A night that was not recorded has no efficiency.

    "0 % sleep efficiency" is a statement about a night of sleep that
    does not exist; the share of a stage that did not occur in a
    recording that **was** made is a true zero.
    """
    summary = summarise([])
    assert summary["epochs"] == 0
    assert summary["sleep_efficiency_percent"] is None
    assert all(value is None for value in summary["stage_percent"].values())

    # A stage that did not occur in a real recording is a true zero.
    summary = summarise(["N2", "N2"])
    assert summary["stage_percent"]["REM"] == 0.0
    assert summary["sleep_efficiency_percent"] == pytest.approx(100.0)


def test_read_edf_epochs_shape():
    epochs = read_edf_epochs(str(_recording()))
    assert epochs.ndim == 3
    assert epochs.shape[1] == 3
    assert epochs.shape[2] == EPOCH_SAMPLES
    assert np.isfinite(epochs).all()
    # Per-recording z-score: the standard deviation is in a sane range.
    assert 0.2 < float(epochs.std()) < 5.0


@requires_model
def test_plugin_classifies_a_single_epoch():
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = SleepStagingPlugin(model_key="sleep_staging_v1", model_manager=manager)
    plugin.load_model()

    epoch = np.zeros((3, EPOCH_SAMPLES), dtype=np.float32)
    prepared = plugin.preprocess(
        InferenceInput(modality="sleep_staging", data_path="memory", data=epoch)
    )
    raw = plugin.infer(prepared, {})
    result = plugin.postprocess(raw, {})
    assert result.success, result.error
    assert result.results["stage"] in STAGE_NAMES
    assert 0.0 <= result.results["confidence"] <= 1.0
    assert sum(result.results["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)


@requires_model
def test_the_plugin_does_not_make_up_an_ahi():
    """The AHI is not in the answer, and the reason is written down.

    The model stages the epochs of the recording; the respiratory events
    are not part of the input. A number for the AHI would be a clinical
    measurement that nobody made.
    """
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = SleepStagingPlugin(model_key="sleep_staging_v1", model_manager=manager)
    plugin.load_model()

    epoch = np.zeros((3, EPOCH_SAMPLES), dtype=np.float32)
    prepared = plugin.preprocess(
        InferenceInput(modality="sleep_staging", data_path="memory", data=epoch)
    )
    raw = plugin.infer(prepared, {})
    result = plugin.postprocess(raw, {})

    assert result.results["ahi"] is None
    assert "not available" in result.results["ahi_reason"]
    assert "annotated events" in result.results["ahi_reason"]
    # And no number that could pass for an AHI is hiding anywhere.
    assert "ahi" not in result.results["summary"]


@requires_model
def test_plugin_scores_a_whole_night():
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = SleepStagingPlugin(model_key="sleep_staging_v1", model_manager=manager)
    plugin.load_model()

    output = plugin.run_inference(
        InferenceInput(modality="sleep_staging", data_path=str(_recording()))
    )
    assert output.success, output.error
    stages = output.results["stages"]
    assert len(stages) > 100
    assert set(stages) <= set(STAGE_NAMES)
    summary = output.results["summary"]
    assert summary["epochs"] == len(stages)
    assert 0.0 <= summary["sleep_efficiency_percent"] <= 100.0
    # The night is what the picture is drawn from: the number of epochs
    # and the length of the recording agree.
    assert summary["total_recording_minutes"] == pytest.approx(
        len(stages) * 30 / 60, abs=0.1
    )


@requires_model
def test_plugin_is_registered():
    from plugins.base import registry

    plugin = register_sleep_staging_plugin(model_key="sleep_staging_v1")
    assert plugin is not None
    assert registry.get("sleep_staging") is plugin
    assert plugin.metadata.name == "sleep_staging"
