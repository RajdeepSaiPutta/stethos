"""Tests for the measurements of the chest X-ray workstation.

The rule: a value that cannot be measured is **absent**, not zero.

The cardiothoracic ratio is the width of the heart over the width of
the thorax, and the thorax is the two lungs together. When the
segmenter did not find one of the lungs, the denominator is the width
of the other lung alone and the "ratio" says nothing about the patient
- and it comes out as a number, because the widths are numbers. The
tests hold the workstation to not printing it.
"""

from __future__ import annotations

import numpy as np

from plugins.cxr import CXRPlugin


def _mask(
    left=(10, 10, 100, 200),
    right=(110, 10, 100, 200),
    heart=(95, 120, 20, 30),
) -> np.ndarray:
    """A segmentation mask: left lung 1, right lung 2, heart 3."""
    mask = np.zeros((256, 256), dtype=np.uint8)
    x, y, w, h = left
    mask[y : y + h, x : x + w] = 1
    x, y, w, h = right
    mask[y : y + h, x : x + w] = 2
    x, y, w, h = heart
    mask[y : y + h, x : x + w] = 3
    return mask


def _plugin() -> CXRPlugin:
    return CXRPlugin()


def test_the_ratio_is_measured_when_both_lungs_are_there():
    mask = _mask()
    measurements, warnings = _plugin()._compute_measurements(mask)

    assert "cardiothoracic_ratio" in measurements
    # The heart is 20 px wide and the thorax 200 px wide.
    assert abs(measurements["cardiothoracic_ratio"] - 0.1) < 0.02
    assert not any("cardiothoracic" in warning for warning in warnings)


def test_the_ratio_is_absent_when_one_lung_was_not_segmented():
    # The right lung is missing: the width of the "thorax" would be the
    # width of the left lung alone, and the ratio would be a number
    # about nothing.
    mask = _mask(right=(0, 0, 0, 0))

    measurements, warnings = _plugin()._compute_measurements(mask)

    assert "cardiothoracic_ratio" not in measurements
    assert any("cardiothoracic ratio is not reported" in w for w in warnings)
    assert any("right lung was not segmented" in w for w in warnings)


def test_the_area_of_a_lung_that_was_not_segmented_is_absent():
    mask = _mask(right=(0, 0, 0, 0))

    measurements, _ = _plugin()._compute_measurements(mask)

    assert "right_lung_area_px" not in measurements
    assert measurements["left_lung_area_px"] > 0


def test_the_area_of_both_lungs_is_measured_when_both_are_there():
    mask = _mask()

    measurements, _ = _plugin()._compute_measurements(mask)

    assert measurements["left_lung_area_px"] > 0
    assert measurements["right_lung_area_px"] > 0
    assert measurements["heart_area_px"] > 0


def test_nothing_is_measured_when_there_is_no_heart():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[10:200, 10:100] = 1
    mask[10:200, 110:200] = 2

    measurements, _ = _plugin()._compute_measurements(mask)

    # Without the heart there is no ratio, and the area of a heart that
    # is not there is not a measurement either.
    assert "cardiothoracic_ratio" not in measurements
    assert "heart_area_px" not in measurements
    assert measurements["left_lung_area_px"] > 0
