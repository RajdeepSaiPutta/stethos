"""Tests for the training/serving parity of the image front ends.

Two models used to be shown something at runtime that the corpus never
contained:

**The CT emphysema model.**  The corpus builder substituted the scanner
padding *after* the resize, while the sidecar substituted it *before*
it, and the sidecar resized the whole frame to 224 while the corpus was
stored at 256 and cropped to 224.  A fifth of every slice is padding, so
the two chains did not describe the same anatomy.  The chain now lives
in one place - :mod:`plugins.ct_emphysema.preprocess` - and both sides
call it.

**The chest X-ray model.**  The runtime resized a float array with
``cv2.INTER_AREA`` while the trainer resized a uint8 array with
``cv2.INTER_LINEAR`` (the default of ``albumentations.A.Resize``).  Two
differences at once: a different interpolation operator and a different
dtype, so the result was not even rounded the same way.

The tests below hold the two ends together.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from plugins.ct_emphysema.preprocess import (  # noqa: E402
    INPUT_SIZE,
    TRAIN_SIZE,
    crop_to_body,
    normalise_hu,
    preprocess_slice,
    resize_square,
)

albumentations = pytest.importorskip(
    "albumentations", reason="albumentations is needed to rebuild the training transform"
)


# -- the CT emphysema front end ---------------------------------------------


def _emphysema_slice(size: int = 512) -> np.ndarray:
    """A slice with scanner padding, a body and some lung inside it."""
    rng = np.random.default_rng(20261202)
    slice_ = np.full((size, size), -3024.0, dtype=np.float32)
    # the body occupies the middle, the lung is inside it
    slice_[80:size - 80, 100:size - 100] = -800.0
    slice_[150:350, 180:330] = -950.0
    # a little structure
    slice_[150:350, 180:330] += rng.normal(0.0, 30.0, size=(200, 150))
    return slice_


def test_the_ct_padding_is_replaced_before_it_can_be_mistaken_for_lung():
    """The padding has to be recognised while it still is the padding.

    Air is what lung looks like, so the padding must be found *before* it
    is turned into air.  This is the order the runtime used to get wrong,
    and the consequence was that its crop could not find the body at all.
    """
    volume = _emphysema_slice()
    cropped = crop_to_body(volume)

    # the crop has to be smaller than the frame: the padding around the
    # body is gone
    assert cropped.shape[0] < volume.shape[0]
    assert cropped.shape[1] < volume.shape[1]

    # and far less of the padding survives
    before = int((volume <= -3024).sum())
    after = int((cropped <= -3024).sum())
    assert after < before

    # if the padding had already been turned into air, the crop could not
    # tell the body from the lung and would leave the frame alone - which
    # is exactly what the old runtime chain did
    air = volume.astype(np.float32)
    air[air <= -3024] = -1000.0
    assert crop_to_body(air).shape == air.shape


def test_the_ct_front_end_resizes_to_256_before_it_crops_to_224():
    """The corpus is stored at 256 and cropped to 224 - not resized to 224.

    The runtime used to resize the whole frame straight to 224, so the
    network saw a different field of view than it was trained on.
    """
    volume = _emphysema_slice()
    tensor = preprocess_slice(volume)

    assert tensor.shape == (1, 1, INPUT_SIZE, INPUT_SIZE)

    # the chain is: crop, resize to 256, normalise, centre-crop to 224
    expected = normalise_hu(resize_square(crop_to_body(volume), TRAIN_SIZE))
    offset = (expected.shape[0] - INPUT_SIZE) // 2
    expected = expected[offset : offset + INPUT_SIZE, offset : offset + INPUT_SIZE]
    assert np.allclose(tensor[0, 0], expected, atol=1e-6)


def test_the_ct_front_end_matches_the_corpus_builder():
    """The sidecar and the corpus builder have to agree pixel for pixel."""
    import prepare_ct_emphysema as corpus

    volume = _emphysema_slice()
    runtime = preprocess_slice(volume)[0, 0]

    # the chain of scripts/prepare_ct_emphysema.py
    built = corpus.normalize_hu(corpus.resize_square(corpus.crop_to_body(volume)))
    offset = (built.shape[0] - INPUT_SIZE) // 2
    built = built[offset : offset + INPUT_SIZE, offset : offset + INPUT_SIZE]

    assert runtime.shape == built.shape
    assert np.abs(runtime.astype(np.float64) - built.astype(np.float64)).max() < 1e-3


def test_the_ct_front_end_shows_the_same_anatomy_as_the_corpus():
    """The cropped chain and the old full-frame chain are not the same image.

    This is the proof that the fix changed something: the old runtime
    chain (pad first, then resize the whole frame to 224) has to differ
    from the corpus chain, otherwise the mismatch was not there.
    """
    volume = _emphysema_slice()

    # what the runtime used to do
    old = volume.astype(np.float32)
    old[old <= -3024] = -1000.0
    old = np.clip(old, -1024.0, 1976.0)
    lo, hi = -1000.0, -400.0
    old = np.clip((old - lo) / (hi - lo), 0.0, 1.0)

    import cv2

    old = cv2.resize(old, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)

    new = preprocess_slice(volume)[0, 0]
    assert np.abs(old - new).max() > 0.01


# -- the chest X-ray front end ----------------------------------------------


def _radiograph(path: Path, size: tuple[int, int] = (700, 900)) -> np.ndarray:
    """A synthetic radiograph on disk, as the corpus holds it."""
    import cv2

    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, size=size, dtype=np.uint8)
    # something radiograph-like: a bright body in the middle
    image[100 : size[0] - 60, 150 : size[1] - 150] = rng.integers(
        120, 220, size=(size[0] - 160, size[1] - 300), dtype=np.uint8
    )
    assert cv2.imwrite(str(path), image)
    return image


def _training_transform():
    """The validation transform of ``python/train_cxr.py``, rebuilt."""
    import albumentations as A

    return A.Compose(
        [
            A.Resize(512, 512),
            A.Normalize(
                mean=[0.485, 0.485, 0.485], std=[0.229, 0.229, 0.229]
            ),
        ]
    )


def test_the_cxr_runtime_resizes_the_same_way_the_trainer_did(tmp_path):
    """The runtime front end has to reproduce the training transform.

    Before the fix the runtime resized a float array with
    ``cv2.INTER_AREA`` and the trainer resized a uint8 array with
    ``cv2.INTER_LINEAR``: the two produced images that differed in every
    pixel.
    """
    from plugins.base import InferenceInput
    from plugins.cxr import CXRPlugin

    path = tmp_path / "radiograph.png"
    _radiograph(path)

    image = np.repeat(_radiograph(path)[:, :, None], 3, axis=2)
    expected = _training_transform()(image=image)["image"]
    expected = np.transpose(expected, (2, 0, 1))

    plugin = CXRPlugin()
    actual = plugin.preprocess(
        InferenceInput(modality="cxr", data_path=str(path))
    )

    assert actual.shape == (1, 3, 512, 512)
    assert np.abs(actual[0] - expected).max() < 1e-5


def test_the_cxr_runtime_does_not_use_area_interpolation(tmp_path):
    """A guard against the old operator coming back."""
    import cv2

    from plugins.base import InferenceInput
    from plugins.cxr import CXRPlugin

    path = tmp_path / "radiograph.png"
    source = _radiograph(path)

    plugin = CXRPlugin()
    actual = plugin.preprocess(
        InferenceInput(modality="cxr", data_path=str(path))
    )[0][0]

    area = cv2.resize(
        source.astype(np.float32) / 255.0,
        (512, 512),
        interpolation=cv2.INTER_AREA,
    )
    area = (area - 0.485) / 0.229
    assert np.abs(actual - area).max() > 1e-3


def test_the_cxr_preprocess_normalises_with_the_imagenet_statistics(tmp_path):
    """The last step of the chain has to be the ImageNet normalisation."""
    from plugins.base import InferenceInput
    from plugins.cxr import CXRPlugin

    path = tmp_path / "radiograph.png"
    _radiograph(path)

    plugin = CXRPlugin()
    raw = plugin._load_image(str(path))
    processed = plugin.preprocess(
        InferenceInput(modality="cxr", data_path=str(path))
    )
    assert np.allclose(processed, (raw - 0.485) / 0.229, atol=1e-6)
