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
    MIN_LUNG_VOLUME_ML,
    OUTPUT_FACTORS,
    PATCH_SIZE,
    CTQuantPlugin,
    _clean_lung_mask,
    _emphysema_grade,
    _ground_glass_grade,
    _looks_like_hounsfield,
    _minimum_shape,
    _window_starts,
    register_ct_quant_plugin,
)

import real_data  # noqa: E402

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

    volume = np.full((30, 64, 64), 0.0, dtype=np.float32)
    volume[5:25, 8:56, 8:56] = -800.0  # 40 960 lung voxels
    volume[5:7, 8:18, 8:18] = -1000.0  # 200 emphysematous voxels
    volume[8:10, 30:40, 30:40] = -500.0  # 200 ground-glass voxels

    # The mask lives on the (1, 2, 2) mm output grid.
    mask = np.zeros((30, 32, 32), dtype=np.float32)
    mask[5:25, 4:28, 4:28] = 1.0

    output = plugin.postprocess(
        {
            "mask": mask,
            "tissue": np.zeros((4, 30, 32, 32), dtype=np.float32),
            "hu": np.zeros((30, 32, 32), dtype=np.float32),
            "volume": volume,
        },
        {},
    )
    assert output.success, output.error
    results = output.results
    assert results["lung_volume_ml"] == pytest.approx(46.08, abs=0.05)
    assert results["lav_percent"] == pytest.approx(100.0 * 200 / 46080, abs=0.01)
    assert results["gg_percent"] == pytest.approx(100.0 * 200 / 46080, abs=0.01)
    assert results["mean_hu"] == pytest.approx(-799.57, abs=0.05)
    assert set(results["tissue_volumes"]) == {
        "normal",
        "emphysema",
        "ground_glass",
        "solid",
    }
    for entry in results["tissue_volumes"].values():
        assert entry["percent_of_lung"] >= 0.0


@requires_model
def test_plugin_quantifies_a_real_chest():
    """The whole path, on a real chest CT.

    The volume is a real slice of the planning CT of a patient of the
    NSCLC-Radiomics cohort - thirty-two slices of the thorax with the
    chest wall in them. It is shipped with the repository, so this test
    runs on every machine, with or without a corpus.

    The chain it exercises is the one a clinician gets: read the volume
    with its voxel size, resample it to the grid the model was trained
    on, find the lung, measure the parenchyma inside it.
    """
    from plugins.base import InferenceInput
    from plugins.base.model_manager import ModelManager

    chest = real_data.ct_chest()
    if chest is None:
        pytest.skip("the chest slice of the NSCLC patient is not in the repository")

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=manager)
    plugin.load_model()

    output = plugin.run_inference(
        InferenceInput(modality="ct_quant", data_path=str(chest))
    )
    assert output.success, output.error
    results = output.results

    # The fractions are measured over the lung that is in the scan.
    assert 0.0 <= results["lav_percent"] <= 100.0
    assert 0.0 <= results["gg_percent"] <= 100.0
    assert -1000.0 <= results["mean_hu"] <= 100.0
    assert set(results["tissue_volumes"]) == {
        "normal",
        "emphysema",
        "ground_glass",
        "solid",
    }
    for entry in results["tissue_volumes"].values():
        assert entry["percent_of_lung"] >= 0.0

    # The scan cuts the lung, so the lung volume of the patient is not
    # reported - the number would be the volume of whatever the scan
    # happened to cover.
    assert results["lung_volume_complete"] is False
    assert results["lung_volume_ml"] is None

    # The model found a lung: the cleanup kept components.
    cleanup = output.metadata["mask_cleanup"]
    assert cleanup["components_kept"] >= 1
    assert cleanup["voxels_kept"] > 0


def test_a_numPy_volume_without_a_voxel_size_is_refused(tmp_path):
    """A NumPy file carries no voxel size, so the millilitres would be a guess."""
    from plugins.base import InferenceInput
    from plugins.base.model_manager import ModelManager

    volume = np.full((16, 32, 32), -850.0, dtype=np.float32)
    path = tmp_path / "volume.npy"
    np.save(path, volume)

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=manager)
    plugin.load_model()

    output = plugin.run_inference(
        InferenceInput(modality="ct_quant", data_path=str(path))
    )
    assert output.success is False
    assert "voxel size" in (output.error or "")

    # With the voxel size stated, the same file is read.
    output = plugin.run_inference(
        InferenceInput(
            modality="ct_quant",
            data_path=str(path),
            options={"voxel_size_mm": [1.0, 1.0, 1.0]},
        )
    )
    assert output.error is None or "voxel size" not in (output.error or "")


def test_a_speckle_of_the_network_is_not_a_lung():
    """The cleanup must not keep a component that is too small to be a lung.

    The cleanup used to keep the largest component "rather than
    reporting no lung at all" when every component was too small. A
    speckle of the network is not a lung: it became a lung of 0.04 ml,
    which the report prints as **0.0 ml** with a hundred per cent of it
    emphysematous. A measurement of nothing, printed as a measurement.
    """
    from plugins.ct_quant.plugin import _patient_envelope, _pool_mean

    # A volume of air with a body in it, and a network that painted a
    # single tiny component as lung.
    volume = np.full((16, 32, 32), -1000.0, dtype=np.float32)
    volume[4:12, 8:24, 8:24] = 40.0  # the body
    mask = np.zeros((16, 16, 16), dtype=np.float32)
    mask[6:8, 8:10, 8:10] = 1.0  # 40 output cells

    envelope = _patient_envelope(volume)
    cleaned, report = _clean_lung_mask(mask, envelope, _pool_mean(volume))

    assert not cleaned.any(), "a speckle of the network was kept as a lung"
    assert report["components_kept"] == 0.0


def test_the_patient_envelope_is_built_in_the_axial_plane():
    """The lung has to end up **inside** the patient.

    The envelope is the body with its holes filled, and the holes of
    the body are the lungs. The filling has to happen in the axial
    plane: in a coronal plane the lung is open at the edge of the
    section whenever the scan is cropped through the chest, so it stays
    outside the patient and the model refuses a volume it could have
    measured.
    """
    from plugins.ct_quant.plugin import _patient_envelope

    # A chest that is cut off at the top and the bottom: the lung is
    # open at the edge of the scan, as it is in every chest CT.
    volume = np.full((16, 32, 32), -1000.0, dtype=np.float32)
    volume[:, 4:28, 4:28] = 40.0  # the body wall
    volume[:, 8:24, 8:24] = -850.0  # the lung inside it

    envelope = _patient_envelope(volume)
    assert envelope[:, 8:24, 8:24].all(), "the lung is not inside the patient"
    # The air around the patient is not inside it.
    assert not envelope[:, 0:4, 0:4].any()


def test_the_lung_volume_is_never_reported_as_zero():
    """A lung below the plausible minimum is not reported at all.

    The volume is printed to one decimal, so a mask of a few hundred
    voxels is a volume of 0.0 ml on the panel - with an emphysema
    percentage of a hundred and a mean attenuation of -1024 HU. The
    answer is a refusal.
    """
    from plugins.base.model_manager import ModelManager

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=manager)
    plugin.load_model()

    volume = np.full((16, 32, 32), -1000.0, dtype=np.float32)
    volume[4:12, 8:24, 8:24] = 40.0
    mask = np.zeros((16, 16, 16), dtype=np.float32)
    mask[6:8, 8:10, 8:10] = 1.0

    output = plugin.postprocess(
        {
            "mask": mask,
            "tissue": np.zeros((4, 16, 16, 16), dtype=np.float32),
            "hu": np.zeros((16, 16, 16), dtype=np.float32),
            "volume": volume,
        },
        {},
    )
    assert output.success is False
    assert "lung" in (output.error or "").lower()
    assert MIN_LUNG_VOLUME_ML > 0.0


def test_a_lung_that_the_scan_cuts_has_no_volume():
    """The lung volume is absent when the scan does not hold the whole lung.

    A lung that runs into the edge of the scan is a lung the scan cuts
    in half. The volume of the part that is in the scan is a real
    number, but it is not the lung volume of the patient - so the
    number is absent and the reason is given. The fractions over the
    lung that is there are still reported: they are ratios inside the
    lung.
    """
    from plugins.base.model_manager import ModelManager

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key="ct_quant_v2", model_manager=manager)
    plugin.load_model()

    volume = np.full((64, 64, 64), -1000.0, dtype=np.float32)
    volume[:, 4:60, 4:60] = 40.0  # the body wall
    volume[:, 8:56, 8:56] = -850.0  # the lung, cut off at the top

    # A mask that covers the lung and runs into the edge of the volume.
    mask = np.zeros((64, 32, 32), dtype=np.float32)
    mask[0:48, 4:28, 4:28] = 1.0

    output = plugin.postprocess(
        {
            "mask": mask,
            "tissue": np.zeros((4, 64, 32, 32), dtype=np.float32),
            "hu": np.zeros((64, 32, 32), dtype=np.float32),
            "volume": volume,
            "data_shape": (64, 64, 64),
        },
        {},
    )
    assert output.success is True, output.error
    assert output.results["lung_volume_ml"] is None
    assert output.results["lung_volume_complete"] is False
    assert output.metadata["lung_cut_off_by_scan_edge"] is True
    # The fractions are still there: they are ratios inside the lung.
    assert 0.0 <= output.results["lav_percent"] <= 100.0


@pytest.mark.corpus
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
    if results["lung_volume_complete"]:
        assert results["lung_volume_ml"] > 100.0
    else:
        # The scan cuts the lung: the volume of the patient is not
        # reported, and the number that is there is not a lung volume.
        assert results["lung_volume_ml"] is None
    assert 0.0 <= results["lav_percent"] <= 100.0
    assert 0.0 <= results["gg_percent"] <= 100.0
    assert -1000.0 <= results["mean_hu"] <= 1000.0
    assert output.metadata["voxel_size_mm"] == [1.0, 1.0, 1.0]

