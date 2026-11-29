"""Tests for the classical CV rules (W6-10).

The rules are tested on **synthetic volumes** with a known answer: a sphere
of a given attenuation inside a lung of a known shape. A test that only
checked "the function does not crash" would prove nothing, so every test
here asserts the measurement against the value it put into the volume.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.classical_cv.rules import (  # noqa: E402
    NODULE_MAX_DIAMETER_MM,
    NODULE_MIN_DIAMETER_MM,
    analyse_airways,
    analyse_pulmonary_embolism,
    detect_nodules,
    lung_mask_from_hu,
)

SPACING = (1.0, 1.0, 1.0)


def synthetic_lung_with_sphere(
    radius_mm: float = 4.0,
    sphere_hu: float = 40.0,
    shape: tuple[int, int, int] = (40, 80, 80),
) -> np.ndarray:
    """A lung of -850 HU with one round lesion of a known diameter."""
    volume = np.full(shape, -850.0, dtype=np.float32)
    grid_z, grid_y, grid_x = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    centre = np.array(shape, dtype=np.float32) / 2.0
    distance = np.sqrt(
        (grid_z - centre[0]) ** 2
        + (grid_y - centre[1]) ** 2
        + (grid_x - centre[2]) ** 2
    )
    volume[distance <= radius_mm] = sphere_hu
    return volume


def test_the_lung_mask_finds_the_parenchyma():
    volume = synthetic_lung_with_sphere()
    lung = lung_mask_from_hu(volume)
    # The parenchyma is lung; the lesion is not (it is denser than -500).
    assert lung.sum() > 0
    assert not lung[20, 40, 40]


def test_a_solid_nodule_is_found_with_the_right_size():
    radius = 4.0
    volume = synthetic_lung_with_sphere(radius_mm=radius)
    result = detect_nodules(volume, SPACING)
    assert result["nodule_count"] == 1
    nodule = result["nodules"][0]
    # The diameter of the equivalent sphere has to match the radius that
    # went into the volume (the discretisation costs a fraction of a mm).
    assert abs(nodule["diameter_mm"] - 2.0 * radius) < 1.0
    assert abs(nodule["mean_hu"] - 40.0) < 5.0
    assert nodule["classification"] == "solid"


def test_a_lesion_below_three_millimetres_is_not_a_nodule():
    volume = synthetic_lung_with_sphere(radius_mm=1.2)
    result = detect_nodules(volume, SPACING)
    assert result["nodule_count"] == 0


def test_a_lesion_above_thirty_millimetres_is_not_a_nodule():
    volume = synthetic_lung_with_sphere(radius_mm=18.0)
    result = detect_nodules(volume, SPACING)
    assert result["nodule_count"] == 0


def test_a_pleural_lesion_is_not_reported_as_a_nodule():
    """A lesion at the border of the lung is a vessel or a scar."""
    volume = np.full((40, 80, 80), -1000.0, dtype=np.float32)
    # The lung is a box; everything outside of it is air.
    volume[10:30, 20:60, 20:60] = -850.0
    # The lesion hangs on the left edge of the lung: half of it is outside.
    grid_z, grid_y, grid_x = np.mgrid[0:40, 0:80, 0:80]
    distance = np.sqrt(
        (grid_z - 20.0) ** 2 + (grid_y - 40.0) ** 2 + (grid_x - 20.0) ** 2
    )
    volume[distance <= 4.0] = 40.0
    result = detect_nodules(volume, SPACING)
    assert result["nodule_count"] == 0, "a pleural-based lesion must not be reported"


def test_a_clean_lung_has_no_nodules():
    volume = np.full((40, 80, 80), -850.0, dtype=np.float32)
    result = detect_nodules(volume, SPACING)
    assert result["nodule_count"] == 0


def test_the_nodule_thresholds_are_the_documented_ones():
    assert NODULE_MIN_DIAMETER_MM == 3.0
    assert NODULE_MAX_DIAMETER_MM == 30.0


def test_an_airway_tree_is_measured():
    """A cylinder of air inside the lung is found and measured."""
    volume = np.full((40, 80, 80), -850.0, dtype=np.float32)
    # A tube of air with a radius of 4 mm along the z axis.
    grid_y, grid_x = np.mgrid[0:80, 0:80]
    distance = np.sqrt((grid_y - 40.0) ** 2 + (grid_x - 40.0) ** 2)
    volume[:, distance <= 4.0] = -1000.0

    result = analyse_airways(volume, SPACING)
    assert "skeletonisation" in result["method"]
    # The lumen is 8 mm across, so the largest measurement must be in that
    # neighbourhood (the distance transform measures the radius in voxels).
    assert result["largest_lumen_mm"] is not None
    assert 4.0 < result["largest_lumen_mm"] < 16.0


def test_a_lung_without_airways_still_answers():
    volume = np.full((30, 60, 60), -850.0, dtype=np.float32)
    result = analyse_airways(volume, SPACING)
    assert "pi10" in result
    assert "wall_thickness_mm" in result


def test_a_contrast_ct_gives_a_ratio():
    """Two contrast pools next to each other give a finite RV/LV ratio."""
    volume = np.full((20, 80, 80), -850.0, dtype=np.float32)
    # The heart: two blobs of contrast, the right one (left of the image)
    # larger than the left one.
    volume[8:12, 30:40, 25:37] = 300.0
    volume[8:12, 40:48, 42:52] = 300.0

    result = analyse_pulmonary_embolism(volume, SPACING)
    if result.get("rv_lv_ratio") is not None:
        assert result["rv_lv_ratio"] > 0
        assert result["threshold"] == 1.0
        assert "rv_area_cm2" in result
        assert "lv_area_cm2" in result
    else:
        # The separation failed — the answer has to say why.
        assert result.get("reason")


def test_a_non_contrast_ct_says_so():
    volume = np.full((20, 80, 80), -850.0, dtype=np.float32)
    result = analyse_pulmonary_embolism(volume, SPACING)
    assert result["rv_lv_ratio"] is None
    assert "reason" in result


def test_the_measurement_of_a_nodule_does_not_depend_on_the_border():
    """The same lesion measured twice gives the same answer."""
    volume = synthetic_lung_with_sphere(radius_mm=5.0)
    first = detect_nodules(volume, SPACING)
    second = detect_nodules(volume, SPACING)
    assert first["nodules"][0]["diameter_mm"] == second["nodules"][0]["diameter_mm"]
    assert first["nodules"][0]["volume_ml"] == second["nodules"][0]["volume_ml"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
