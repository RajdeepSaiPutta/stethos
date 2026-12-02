"""Tests for the classical CV plugin (the 10th sidecar plugin)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base import InferenceInput, registry  # noqa: E402
from plugins.classical_cv.plugin import (  # noqa: E402
    ANALYSES,
    ClassicalCVPlugin,
    register_classical_cv_plugin,
)


#: The voxel size of the synthetic volume: it is 1 mm isotropic, and the
#: plugin has to be told, because a NumPy file carries no voxel size.
VOXEL_SIZE = {"voxel_size_mm": [1.0, 1.0, 1.0]}


@pytest.fixture()
def volume_file(tmp_path: Path) -> str:
    """A CT volume with one round lesion of a known diameter."""
    shape = (24, 64, 64)
    volume = np.full(shape, -850.0, dtype=np.float32)
    grid_z, grid_y, grid_x = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    centre = np.array(shape, dtype=np.float32) / 2.0
    distance = np.sqrt(
        (grid_z - centre[0]) ** 2
        + (grid_y - centre[1]) ** 2
        + (grid_x - centre[2]) ** 2
    )
    volume[distance <= 4.0] = 40.0
    path = tmp_path / "volume.npy"
    np.save(path, volume)
    return str(path)


def test_the_plugin_is_registered():
    plugin = register_classical_cv_plugin()
    assert registry.get("classical_cv") is plugin
    assert plugin.metadata.name == "classical_cv"
    # No weights, no GPU.
    assert plugin.metadata.gpu_memory_mb == 0
    assert plugin.metadata.supported_devices == ["cpu"]


def test_the_three_analyses_are_offered():
    plugin = ClassicalCVPlugin()
    assert set(ANALYSES) == {"nodule", "airway", "embolism"}


def test_the_nodule_analysis_finds_the_lesion(volume_file: str):
    plugin = ClassicalCVPlugin()
    output = plugin.run_inference(
        InferenceInput(
            modality="classical_cv",
            data_path=volume_file,
            options={"analysis": "nodule", **VOXEL_SIZE},
        )
    )
    assert output.success, output.error
    assert output.results["analysis"] == "nodule"
    assert output.results["nodule_count"] == 1
    nodule = output.results["nodules"][0]
    assert abs(nodule["diameter_mm"] - 8.0) < 1.5
    assert "clinical_note" in output.results


def test_the_airway_analysis_runs(volume_file: str):
    plugin = ClassicalCVPlugin()
    output = plugin.run_inference(
        InferenceInput(
            modality="classical_cv",
            data_path=volume_file,
            options={"analysis": "airway", **VOXEL_SIZE},
        )
    )
    assert output.success, output.error
    assert output.results["analysis"] == "airway"
    assert "pi10" in output.results
    assert "wall_thickness_mm" in output.results


def test_the_embolism_analysis_runs(volume_file: str):
    plugin = ClassicalCVPlugin()
    output = plugin.run_inference(
        InferenceInput(
            modality="classical_cv",
            data_path=volume_file,
            options={"analysis": "embolism", **VOXEL_SIZE},
        )
    )
    assert output.success, output.error
    assert output.results["analysis"] == "embolism"
    assert "rv_lv_ratio" in output.results


def test_an_unknown_analysis_fails_with_a_clear_message(volume_file: str):
    plugin = ClassicalCVPlugin()
    output = plugin.run_inference(
        InferenceInput(
            modality="classical_cv",
            data_path=volume_file,
            options={"analysis": "nonsense", **VOXEL_SIZE},
        )
    )
    assert not output.success
    assert "unknown analysis" in (output.error or "")


def test_a_missing_file_fails_with_a_clear_message():
    plugin = ClassicalCVPlugin()
    output = plugin.run_inference(
        InferenceInput(modality="classical_cv", data_path="/nonexistent/file.npy")
    )
    assert not output.success
    assert output.error


def test_a_numPy_volume_without_a_voxel_size_is_refused(volume_file: str):
    """The measurements are in millimetres, so the voxel size is needed.

    A NumPy file holds an array and nothing else. Without the voxel
    size the diameter of a nodule would be in the wrong unit, and a
    reader would believe it.
    """
    plugin = ClassicalCVPlugin()
    output = plugin.run_inference(
        InferenceInput(
            modality="classical_cv",
            data_path=volume_file,
            options={"analysis": "nodule"},
        )
    )
    assert not output.success
    assert "voxel size" in (output.error or "")


def test_the_plugin_needs_no_model_file():
    """The plugin is rules, not weights: load_model must not fail."""
    import torch

    plugin = ClassicalCVPlugin()
    plugin.load_model(torch.device("cpu"))
    assert plugin._loaded
    plugin.unload_model()
    assert not plugin._loaded


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
