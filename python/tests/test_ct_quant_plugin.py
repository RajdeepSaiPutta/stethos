"""Tests for the CT quantitative preparation helpers and the sidecar plugin.

The ONNX-backed part is skipped when the model is not installed, so the
suite stays green on a fresh clone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from plugins.ct_quant.plugin import (  # noqa: E402
    OUTPUT_FACTORS,
    PATCH_SIZE,
    CTQuantPlugin,
    _emphysema_grade,
    _ground_glass_grade,
    _looks_like_hounsfield,
    _minimum_shape,
    _window_starts,
    register_ct_quant_plugin,
)

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "ct_quant_v2.onnx"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="ct_quant_v2.onnx is not installed"
)

#: The extracted TotalSegmentator archive (the expert lung masks live there).
TOTALSEG_ROOT = REPO_ROOT / "data" / "raw" / "totalsegmentator" / (
    "Totalsegmentator_dataset_v201"
)


def _real_chest_subject():
    """The smallest chest CT of the TotalSegmentator archive, or ``None``.

    The test uses a real scan because the network is trained on real scans:
    a synthetic phantom does not contain the context (body wall, vessels,
    neighbouring organs) that the model relies on.
    """
    import csv

    meta = TOTALSEG_ROOT / "meta.csv"
    if not meta.exists():
        return None

    with meta.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    chest = [row for row in rows if "chest" in row.get("study_type", "").lower()]
    if not chest:
        return None

    best = None
    best_size = None
    for row in chest:
        subject = TOTALSEG_ROOT / row["image_id"]
        scan = subject / "ct.nii.gz"
        if not scan.exists():
            continue
        size = scan.stat().st_size
        if best_size is None or size < best_size:
            best, best_size = subject, size
    return best


# ---------------------------------------------------------------------------
# preparation helpers
# ---------------------------------------------------------------------------


def test_tissue_labels_follow_the_hu_bands():
    from prepare_ct_quant import (
        TISSUE_EMPHYSEMA,
        TISSUE_GROUND_GLASS,
        TISSUE_NORMAL,
        TISSUE_SOLID,
        tissue_labels,
    )

    hu = np.array([-1000.0, -900.0, -500.0, 0.0, -1000.0], dtype=np.float32)
    lung = np.array([True, True, True, True, False])
    labels = tissue_labels(hu, lung)
    assert labels[0] == TISSUE_EMPHYSEMA
    assert labels[1] == TISSUE_NORMAL
    assert labels[2] == TISSUE_GROUND_GLASS
    assert labels[3] == TISSUE_SOLID
    assert labels[4] == 0, "outside the lung everything is background"


def test_pool_hu_averages_only_inside_the_lung():
    from prepare_ct_quant import NO_LUNG_HU, pool_hu

    hu = np.zeros((2, 2, 2), dtype=np.float32)
    hu[0, 0, 0] = -1000.0
    hu[0, 0, 1] = -800.0
    hu[0, 1, 0] = 100.0  # outside the lung - must not drag the mean down
    lung = np.zeros((2, 2, 2), dtype=bool)
    lung[0, 0, 0] = True
    lung[0, 0, 1] = True

    # Pool the last axis by two, so [0, 0, 0] and [0, 0, 1] share a block.
    pooled = pool_hu(hu, lung, factors=(1, 1, 2))
    assert pooled.shape == (2, 2, 1)
    assert pooled[0, 0, 0] == pytest.approx(-900.0)
    # A block without any lung voxel carries the sentinel.
    assert pooled[1, 1, 0] == pytest.approx(NO_LUNG_HU)


def test_pool_fraction_counts_the_lung_voxels():
    from prepare_ct_quant import pool_fraction

    lung = np.zeros((2, 2, 2), dtype=bool)
    lung[0, 0, 0] = True
    lung[0, 0, 1] = True
    # Pool the last axis by two, so [0, 0, 0] and [0, 0, 1] share a block.
    fraction = pool_fraction(lung, factors=(1, 1, 2))
    assert fraction.shape == (2, 2, 1)
    assert fraction[0, 0, 0] == pytest.approx(1.0)
    assert fraction[1, 1, 0] == pytest.approx(0.0)


def test_pool_hu_respects_the_output_grid():
    from prepare_ct_quant import OUTPUT_SIZE, label_factors

    factors = label_factors(96)
    assert factors == (1, 2, 2)
    assert 96 // factors[0] == OUTPUT_SIZE[0]
    assert 96 // factors[1] == OUTPUT_SIZE[1]
    assert 96 // factors[2] == OUTPUT_SIZE[2]


def test_tissue_from_hu_is_a_pure_function_of_the_attenuation():
    from prepare_ct_quant import (
        TISSUE_EMPHYSEMA,
        TISSUE_GROUND_GLASS,
        TISSUE_NORMAL,
        TISSUE_SOLID,
        tissue_from_hu,
    )

    pooled = np.array([-1000.0, -900.0, -500.0, 0.0, -3000.0], dtype=np.float32)
    labels = tissue_from_hu(pooled)
    assert labels[0] == TISSUE_EMPHYSEMA
    assert labels[1] == TISSUE_NORMAL
    assert labels[2] == TISSUE_GROUND_GLASS
    assert labels[3] == TISSUE_SOLID
    assert labels[4] == 0, "the no-lung sentinel stays background"


def test_reference_metrics_match_the_manual_computation():
    from prepare_ct_quant import lung_reference_metrics

    hu = np.array([-1000.0, -900.0, -600.0, 0.0], dtype=np.float32)
    lung = np.array([True, True, True, False])
    # 10 x 10 x 10 mm voxels -> 1 ml each.
    metrics = lung_reference_metrics(hu, lung, (10.0, 10.0, 10.0))
    assert metrics["lung_volume_ml"] == pytest.approx(3.0)
    # One voxel below -950 HU and one between -700 and -250 HU.
    assert metrics["lav_percent"] == pytest.approx(100.0 / 3.0, abs=0.01)
    assert metrics["gg_percent"] == pytest.approx(100.0 / 3.0, abs=0.01)
    assert metrics["mean_hu"] == pytest.approx(-833.333, abs=0.1)


def test_window_starts_cover_the_whole_volume():
    starts = _window_starts(350, PATCH_SIZE[0], 48)
    assert starts[0] == 0
    assert starts[-1] + PATCH_SIZE[0] >= 350
    assert all(b - a <= 48 for a, b in zip(starts, starts[1:]))


def test_minimum_shape_pads_to_a_whole_patch():
    assert _minimum_shape((10, 10, 10)) == (96, 96, 96)
    # An odd in-plane size has to be rounded up to an even one.
    assert _minimum_shape((200, 97, 101)) == (200, 98, 102)


def test_severity_grades():
    assert _emphysema_grade(0.5) == "none"
    assert _emphysema_grade(7.0) == "moderate"
    assert _emphysema_grade(35.0) == "very severe"
    assert _ground_glass_grade(1.0) == "none"
    assert _ground_glass_grade(10.0) == "mild"
    assert _ground_glass_grade(40.0) == "moderate"


def test_a_volume_without_hounsfield_units_is_recognised():
    """A CT written as an 8-bit windowed image is not a CT any more.

    Half of the COVID-19-CT-Seg benchmark is stored that way, and the
    model would otherwise answer "there is no lung" for a chest full of
    lung - a finding a reader would believe.
    """
    windowed = np.arange(256, dtype=np.float32).reshape(16, 16, 1)
    assert _looks_like_hounsfield(windowed) is False

    normalised = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    assert _looks_like_hounsfield(normalised) is False

    # A real CT has air at about -1000 HU.
    ct = np.array([-1000.0, -800.0, 40.0, 1200.0], dtype=np.float32)
    assert _looks_like_hounsfield(ct) is True

    # An empty volume is not a CT either.
    assert _looks_like_hounsfield(np.zeros(0, dtype=np.float32)) is False


def test_the_plugin_refuses_a_volume_without_hounsfield_units(tmp_path):
    """The error has to say why, not just fail."""
    from plugins.base import InferenceInput
    from plugins.base.model_manager import ModelManager

    path = tmp_path / "windowed.npy"
    np.save(path, np.arange(256, dtype=np.float32).reshape(16, 16, 1))

    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=ModelManager(MODEL_DIR))
    output = plugin.run_inference(
        InferenceInput(modality="ct_quant", data_path=str(path))
    )
    assert output.success is False
    assert "Hounsfield" in (output.error or "")


def test_model_predicts_mask_attenuation_and_tissue():
    """The three heads have to agree on the output grid."""
    import torch

    pytest.importorskip(
        "torchvision", reason="the backbone of the model is a torchvision network"
    )

    from plugins.ct_quant.model import OUTPUT_SIZE, CTQuantModel

    model = CTQuantModel(pretrained=False)
    model.eval()
    with torch.no_grad():
        mask, hu, tissue = model(torch.zeros(1, 1, 96, 96, 96))
    assert mask.shape == (1, 1) + OUTPUT_SIZE
    assert hu.shape == (1, 1) + OUTPUT_SIZE
    assert tissue.shape == (1, 4) + OUTPUT_SIZE
    # The trainable budget is 5 M parameters.
    assert model.trainable_parameters() < 5_000_000


def test_plugin_and_model_agree_on_the_hu_bands():
    import torch

    from plugins.ct_quant.model import tissue_from_hu as model_tissue
    from plugins.ct_quant.plugin import _tissue_from_hu as plugin_tissue

    hu = torch.tensor([-1000.0, -900.0, -500.0, 0.0], dtype=torch.float32)
    expected = model_tissue(hu).numpy()
    assert list(plugin_tissue(hu.numpy())) == list(expected)


def test_the_quantification_runs_on_the_native_voxels():
    """LAV% is the fraction of 1 mm lung voxels below -950 HU."""
    from plugins.ct_quant.plugin import _tissue_from_hu, _upsample

    # A 2 x 2 x 2 block grid that covers a 2 x 4 x 4 mm region.
    probability = np.ones((2, 2, 2), dtype=np.float32)
    full = _upsample(probability, order=1)
    assert full.shape == (2, 4, 4)

    hu = np.full((2, 4, 4), -800.0, dtype=np.float32)
    hu[0, 0, 0] = -1000.0
    tissue = _tissue_from_hu(hu)
    assert tissue[0, 0, 0] == 2  # emphysema
    assert tissue[0, 0, 1] == 1  # normal
    # One emphysematic voxel out of 32.
    assert 100.0 * (tissue == 2).sum() / tissue.size == pytest.approx(3.125)


# ---------------------------------------------------------------------------
# sidecar plugin
# ---------------------------------------------------------------------------


def test_plugin_is_registered():
    from plugins.base import registry

    plugin = register_ct_quant_plugin(model_key="ct_quant_v2")
    assert plugin is not None
    assert registry.get("ct_quant") is plugin
    assert plugin.metadata.name == "ct_quant"
    assert plugin.lazy is True


@requires_model
def test_plugin_quantifies_a_known_mask():
    """The clinical numbers are the HU bands of the native lung voxels.

    The mask is fed in directly, so the test pins the measurement maths and
    not the network - the network is measured by the volume-level evaluation
    script against the expert TotalSegmentator masks.
    """
    from plugins.base.model_manager import ModelManager

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=manager)
    plugin.load_model()

    volume = np.full((20, 64, 64), 0.0, dtype=np.float32)
    volume[5:15, 16:48, 16:48] = -800.0  # 10 240 lung voxels
    volume[5:7, 16:26, 16:26] = -1000.0  # 200 emphysematous voxels
    volume[8:10, 30:40, 30:40] = -500.0  # 200 ground-glass voxels

    # The mask lives on the (1, 2, 2) mm output grid.
    mask = np.zeros((20, 32, 32), dtype=np.float32)
    mask[5:15, 8:24, 8:24] = 1.0

    output = plugin.postprocess(
        {
            "mask": mask,
            "tissue": np.zeros((4, 20, 32, 32), dtype=np.float32),
            "hu": np.zeros((20, 32, 32), dtype=np.float32),
            "volume": volume,
        },
        {},
    )
    assert output.success, output.error
    results = output.results
    assert results["lung_volume_ml"] == pytest.approx(10.24, abs=0.05)
    assert results["lav_percent"] == pytest.approx(100.0 * 200 / 10240, abs=0.01)
    assert results["gg_percent"] == pytest.approx(100.0 * 200 / 10240, abs=0.01)
    assert results["mean_hu"] == pytest.approx(-798.05, abs=0.05)
    assert set(results["tissue_volumes"]) == {
        "normal",
        "emphysema",
        "ground_glass",
        "solid",
    }
    for entry in results["tissue_volumes"].values():
        assert entry["percent_of_lung"] >= 0.0


@requires_model
def test_plugin_finds_the_lung_in_a_real_scan(tmp_path):
    """A real chest CT has to come back with a lung volume and sane numbers."""
    from plugins.base import InferenceInput
    from plugins.base.model_manager import ModelManager

    subject = _real_chest_subject()
    if subject is None:
        pytest.skip("the TotalSegmentator archive is not available")

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=manager)
    plugin.load_model()

    output = plugin.run_inference(
        InferenceInput(modality="ct_quant", data_path=str(subject / "ct.nii.gz"))
    )
    assert output.success, output.error
    results = output.results
    assert results["lung_volume_ml"] > 100.0
    assert 0.0 <= results["lav_percent"] <= 100.0
    assert 0.0 <= results["gg_percent"] <= 100.0
    assert -1000.0 <= results["mean_hu"] <= 100.0
    assert output.metadata["voxel_size_mm"] == [1.0, 1.0, 1.0]

