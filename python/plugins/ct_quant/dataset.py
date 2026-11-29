"""Dataset wrapper for the CT quantitative memmap corpus.

The corpus stores two memmaps per split: the HU patch (``*_data.npy``) and
the expert lung mask at the same 1 mm resolution (``*_mask.npy``). Both are
written in lockstep, so the index of one addresses the other.

The model predicts three things on a ``(96, 48, 48)`` grid:

* the **lung mask** (binary),
* the **local lung attenuation** (mean HU of the lung voxels per block), and
* an auxiliary **tissue class** (normal / emphysema / ground glass / solid).

The two auxiliary targets are derived here, from the (possibly augmented)
patch and mask, instead of being stored. That guarantees they can never
drift out of sync with the data, and it keeps the corpus to two arrays.

The clinical numbers (LAV%, GG%, mean HU) are *not* read off the auxiliary
heads: they are the standard HU thresholding of the **native 1 mm voxels**
inside the predicted lung mask, which is what the literature defines them
to be.

Training augmentations stay physically plausible: small rotations and
flips, Gaussian noise, HU window jitter.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

PYTHON_ROOT = Path(__file__).resolve().parents[2]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from plugins.base.memmap_dataset import MemmapDataset  # noqa: E402

#: The kinds of "no lung" a negative patch can be.  The corpus records
#: which one it is, so the validation can tell the false-positive rate of
#: a patch that looks like lung from the one of the air around the
#: patient - the two fail differently and one average hides it.
NEGATIVE_KINDS = ("none", "tissue", "lung_like", "air")
NEGATIVE_KIND_CODE = {name: index for index, name in enumerate(NEGATIVE_KINDS)}

__all__ = [
    "CTQuantDataset",
    "build_datasets",
    "HU_MIN",
    "HU_MAX",
    "NO_LUNG_HU",
    "EMPHYSEMA_HU",
    "NORMAL_HU",
    "GROUND_GLASS_HU",
    "OUTPUT_FACTORS",
]

HU_MIN = -1024.0
HU_MAX = 1976.0

#: Sentinel for "this output-grid block has no lung".
NO_LUNG_HU = -3000.0

#: Clinical thresholds the tissue classes are defined by.
EMPHYSEMA_HU = -950.0
NORMAL_HU = -700.0
GROUND_GLASS_HU = -250.0

#: The dense head predicts at 1 mm through-plane and 2 mm in-plane.
OUTPUT_FACTORS = (1, 2, 2)


def _normalise(hu: np.ndarray) -> np.ndarray:
    """Scale HU into a range the encoder can work with.

    ``x = (HU + 1000) / 1000`` maps air to 0 and dense tissue to ~3; the
    clip keeps bone and air-outside-lung from dominating the activations.
    """
    scaled = (hu + 1000.0) / 1000.0
    return np.clip(scaled, -1.1, 3.0).astype(np.float32)


def _tissue_from_hu(pooled_hu: np.ndarray) -> np.ndarray:
    """Categorical tissue labels (1..4, 0 = background) from a HU map."""
    labels = np.zeros(pooled_hu.shape, dtype=np.uint8)
    inside = pooled_hu > NO_LUNG_HU
    labels[inside & (pooled_hu < EMPHYSEMA_HU)] = 2
    labels[inside & (pooled_hu >= EMPHYSEMA_HU) & (pooled_hu < NORMAL_HU)] = 1
    labels[inside & (pooled_hu >= NORMAL_HU) & (pooled_hu < GROUND_GLASS_HU)] = 3
    labels[inside & (pooled_hu >= GROUND_GLASS_HU)] = 4
    return labels


def pool_hu(
    hu: np.ndarray, lung: np.ndarray, factors: Tuple[int, int, int] = OUTPUT_FACTORS
) -> np.ndarray:
    """Mean HU of the lung voxels in each output-grid block.

    A block without any lung voxel gets the :data:`NO_LUNG_HU` sentinel.
    """
    fd, fh, fw = factors
    d, h, w = hu.shape[0] // fd, hu.shape[1] // fh, hu.shape[2] // fw
    hu_blocks = hu.reshape(d, fd, h, fh, w, fw).astype(np.float32)
    lung_blocks = lung.reshape(d, fd, h, fh, w, fw).astype(np.float32)
    counts = lung_blocks.sum(axis=(1, 3, 5))
    sums = (hu_blocks * lung_blocks).sum(axis=(1, 3, 5))
    pooled = np.where(counts > 0, sums / np.maximum(counts, 1.0), NO_LUNG_HU)
    return pooled.astype(np.float32)


def pool_fraction(
    lung: np.ndarray, factors: Tuple[int, int, int] = OUTPUT_FACTORS
) -> np.ndarray:
    """The fraction of each output-grid block that is lung."""
    fd, fh, fw = factors
    d, h, w = lung.shape[0] // fd, lung.shape[1] // fh, lung.shape[2] // fw
    blocks = lung.reshape(d, fd, h, fh, w, fw).astype(np.float32)
    return blocks.mean(axis=(1, 3, 5)).astype(np.float32)


def _rotate(volume: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a 3D array in the first two axes with nearest-neighbour sampling."""
    from scipy.ndimage import rotate

    return rotate(volume, angle, axes=(0, 1), reshape=False, order=0, mode="nearest")


class CTQuantDataset(Dataset):
    """Returns ``(hu_patch, mask, pooled_hu, tissue_label)`` tuples."""

    def __init__(
        self,
        data_path: Path | str,
        index_path: Optional[Path | str] = None,
        mask_path: Optional[Path | str] = None,
        mask_index_path: Optional[Path | str] = None,
        augment: bool = False,
    ):
        self.base = MemmapDataset(data_path, index_path)
        data_path = Path(data_path)
        if mask_path is None:
            mask_path = data_path.with_name(data_path.name.replace("_data.npy", "_mask.npy"))
        if mask_index_path is None:
            mask_index_path = Path(mask_path).with_name(
                Path(mask_path).name.replace("_mask.npy", "_mask_index.json")
            )
        self.masks = MemmapDataset(mask_path, mask_index_path, dtype=np.uint8)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.base)

    def _augment(self, hu: np.ndarray, lung: np.ndarray):
        rng = np.random.default_rng()

        # Random flip along one axis.
        if rng.random() < 0.5:
            axis = int(rng.integers(0, 3))
            hu = np.flip(hu, axis=axis).copy()
            lung = np.flip(lung, axis=axis).copy()

        # Small rotation in the first two axes. The mask is rotated with the
        # same transform, so the two stay consistent.
        if rng.random() < 0.5:
            angle = float(rng.uniform(-12.0, 12.0))
            hu = _rotate(hu, angle)
            lung = _rotate(lung, angle)

        # Gaussian noise.
        sigma = float(rng.uniform(0.0, 40.0))
        if sigma > 0:
            hu = hu + rng.normal(0.0, sigma, size=hu.shape).astype(np.float32)

        # HU window jitter: shift the whole window by up to 40 HU.
        shift = float(rng.uniform(-40.0, 40.0))
        hu = hu + shift

        return hu, lung

    def __getitem__(self, idx: int) -> Dict:
        item = self.base[idx]
        mask_item = self.masks[idx]
        hu = np.asarray(item["sample"], dtype=np.float32)
        lung = np.asarray(mask_item["sample"], dtype=bool)

        if self.augment:
            hu, lung = self._augment(hu, lung)

        # The auxiliary targets are derived from the *same* (augmented)
        # patch and mask the network sees.
        pooled_hu = pool_hu(hu, lung)
        fraction = pool_fraction(lung)
        # A block counts as lung when at least half of it is lung: that is
        # the smooth, learnable version of the 1 mm mask.
        block_mask = (fraction >= 0.5).astype(np.float32)
        tissue = _tissue_from_hu(pooled_hu)
        # The regression target is the normalised attenuation; the sentinel
        # is replaced by 0 so it cannot pull the prediction.
        hu_target = np.where(block_mask > 0, (pooled_hu + 1000.0) / 1000.0, 0.0)

        return {
            "sample": torch.from_numpy(_normalise(hu))[None],
            "mask": torch.from_numpy(block_mask)[None],
            "hu": torch.from_numpy(hu_target.astype(np.float32))[None],
            "tissue": torch.from_numpy(tissue.astype(np.int64)),
            # The native-resolution truth, kept for the clinical evaluation.
            "lung": torch.from_numpy(lung.astype(np.uint8))[None],
            "hu_raw": torch.from_numpy(hu.astype(np.float32))[None],
            # Which kind of "no lung" this patch is, as a number: the
            # metadata of a patch is a dictionary of strings, and the
            # loader cannot collate that.  The code is always present, so
            # every batch has the same shape.
            "negative_kind": torch.tensor(
                NEGATIVE_KIND_CODE.get(str(item["meta"].get("negative_kind", "none")), 0),
                dtype=torch.long,
            ),
        }


def build_datasets(
    data_dir: Path | str,
) -> Tuple[CTQuantDataset, Optional[CTQuantDataset], Optional[CTQuantDataset]]:
    """Build the train / validation / test datasets from a prepared corpus."""
    data_dir = Path(data_dir)
    train = CTQuantDataset(
        data_dir / "train_data.npy", data_dir / "train_index.json", augment=True
    )
    val = None
    test = None
    if (data_dir / "val_data.npy").exists():
        val = CTQuantDataset(
            data_dir / "val_data.npy", data_dir / "val_index.json", augment=False
        )
    if (data_dir / "test_data.npy").exists():
        test = CTQuantDataset(
            data_dir / "test_data.npy", data_dir / "test_index.json", augment=False
        )
    return train, val, test
