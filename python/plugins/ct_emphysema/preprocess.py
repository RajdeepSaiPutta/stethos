"""The front end of the CT emphysema model.

Training and inference have to agree, so every step of the chain lives
here and both the corpus builder (``scripts/prepare_ct_emphysema.py``) and
the sidecar plugin call the same functions.

The chain, in this order:

1. **crop the scanner padding away** - the padding is the value
   ``-3024`` and the body is everything above it.  The crop has to see
   the padding *as it is*: once the padding has been turned into air it
   cannot be told apart from the lung.
2. **resize** the slice to 256 x 256 (bilinear, anti-aliased).
3. **normalise** the Hounsfield units into the lung window, ``-1000`` to
   ``-400`` HU, scaled onto ``[0, 1]``.
4. **crop** the centre 224 x 224 out of it - the size the graph takes.

The corpus stores the result of step 3 and the training dataset takes a
**random** 224 x 224 crop out of it; the sidecar takes the centre one,
which is one of the crops the model was trained on.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "INPUT_SIZE",
    "LUNG_WINDOW",
    "OUT_OF_FOV",
    "TRAIN_SIZE",
    "crop_to_body",
    "normalise_hu",
    "preprocess_slice",
    "resize_square",
]

#: The classic lung window, in Hounsfield units.
LUNG_WINDOW = (-1000.0, -400.0)

#: The scanner padding value of this corpus.
OUT_OF_FOV = -3024

#: The size the corpus is stored at.
TRAIN_SIZE = 256

#: The size the graph takes.
INPUT_SIZE = 224

#: How much of the body is kept around the bounding box.
BODY_MARGIN = 8


def crop_to_body(image: np.ndarray, margin: int = BODY_MARGIN) -> np.ndarray:
    """Crop the scanner padding away, keeping the body region.

    The padding is the value ``OUT_OF_FOV``; the body is everything above
    it.  This has to run **before** the padding is turned into air,
    because air is what the lung looks like too.
    """
    image = np.asarray(image)
    body = image > (OUT_OF_FOV + 1)
    if not body.any():
        return image
    rows = np.where(body.any(axis=1))[0]
    cols = np.where(body.any(axis=0))[0]
    r0 = max(0, rows[0] - margin)
    r1 = min(image.shape[0], rows[-1] + margin + 1)
    c0 = max(0, cols[0] - margin)
    c1 = min(image.shape[1], cols[-1] + margin + 1)
    return image[r0:r1, c0:c1]


def resize_square(image: np.ndarray, size: int = TRAIN_SIZE) -> np.ndarray:
    """Resize to ``size`` x ``size`` (bilinear, aspect ratio not preserved)."""
    image = np.asarray(image)
    if image.shape[0] == size and image.shape[1] == size:
        return image
    try:
        from skimage.transform import resize

        return resize(
            image,
            (size, size),
            order=1,
            mode="edge",
            anti_aliasing=True,
            preserve_range=True,
        )
    except ImportError as exc:
        # The fallback is the torch resize, and torch is a **training**
        # package: the shipped sidecar does not carry it. So when neither
        # is there the message has to say which package is missing -
        # a bare "No module named 'torch'" would send whoever reads it
        # looking for the wrong thing.
        try:
            import torch
            import torch.nn.functional as F
        except ImportError as torch_exc:
            raise ImportError(
                "the resize needs scikit-image or torch: install scikit-image "
                "(the sidecar ships it)"
            ) from torch_exc

        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32))[None, None]
        resized = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
        return resized[0, 0].numpy()


def normalise_hu(volume: np.ndarray) -> np.ndarray:
    """Clip the Hounsfield units to the lung window and scale to ``[0, 1]``."""
    hu = np.asarray(volume, dtype=np.float32)
    hu[hu <= OUT_OF_FOV] = -1000.0  # outside the field of view is air
    hu = np.clip(hu, -1024.0, 1976.0)
    lo, hi = LUNG_WINDOW
    scaled = (hu - lo) / (hi - lo)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def preprocess_slice(volume: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """The whole chain, ending in the tensor the graph takes.

    The result is ``[1, 1, size, size]``: the lung window of the slice,
    normalised onto ``[0, 1]``.
    """
    hu = np.asarray(volume)
    cropped = crop_to_body(hu)
    resized = resize_square(cropped, TRAIN_SIZE)
    scaled = normalise_hu(resized)
    if scaled.shape[0] != size or scaled.shape[1] != size:
        offset_y = max(0, (scaled.shape[0] - size) // 2)
        offset_x = max(0, (scaled.shape[1] - size) // 2)
        scaled = scaled[offset_y : offset_y + size, offset_x : offset_x + size]
    return np.ascontiguousarray(scaled[None, None, :, :], dtype=np.float32)
