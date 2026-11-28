"""Dataset wrapper for the CT emphysema memmap corpus.

Adds the 3D-consistent augmentations used during training (flips, affine
rotations, scale, intensity jitter, random erasing) while the validation and
test splits stay deterministic.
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

__all__ = ["EmphysemaDataset", "build_datasets"]


class EmphysemaDataset(Dataset):
    """Wraps :class:`MemmapDataset` and returns augmented tensors."""

    def __init__(
        self,
        data_path: Path | str,
        index_path: Optional[Path | str] = None,
        augment: bool = False,
        crop_size: Optional[int] = None,
    ):
        self.base = MemmapDataset(data_path, index_path)
        self.augment = augment
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.base)

    def _augment(self, image: torch.Tensor) -> torch.Tensor:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import v2

        transforms = []
        if torch.rand(1).item() < 0.5:
            transforms.append(v2.RandomHorizontalFlip(p=1.0))
        transforms.append(
            v2.RandomAffine(
                degrees=15,
                translate=(0.03, 0.03),
                scale=(0.9, 1.1),
                interpolation=InterpolationMode.BILINEAR,
            )
        )
        transforms.append(v2.RandomApply([v2.ColorJitter(brightness=0.15, contrast=0.2)], p=0.7))
        transforms.append(v2.RandomErasing(p=0.2, scale=(0.02, 0.08), value=0.0))

        for transform in transforms:
            image = transform(image)
        return image

    def __getitem__(self, idx: int) -> Dict:
        item = self.base[idx]
        image = torch.from_numpy(np.asarray(item["sample"], dtype=np.float32))[None]  # [1, H, W]
        if self.augment:
            image = self._augment(image)
        if self.crop_size and image.shape[-1] > self.crop_size:
            top = int(torch.randint(0, image.shape[-2] - self.crop_size + 1, (1,)).item())
            left = int(torch.randint(0, image.shape[-1] - self.crop_size + 1, (1,)).item())
            image = image[:, top : top + self.crop_size, left : left + self.crop_size]
        return {
            "sample": image,
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
            "severity": torch.tensor(
                float(item["clinical"][0]) if len(item["clinical"]) else 0.0, dtype=torch.float32
            ),
            "meta": item["meta"],
        }


def build_datasets(
    data_dir: Path | str,
    crop_size: Optional[int] = None,
) -> Tuple[EmphysemaDataset, EmphysemaDataset, Optional[EmphysemaDataset]]:
    """Build the train / validation / test datasets from a prepared corpus."""
    data_dir = Path(data_dir)
    train = EmphysemaDataset(
        data_dir / "train_data.npy", data_dir / "train_index.json", augment=True, crop_size=crop_size
    )
    val = EmphysemaDataset(
        data_dir / "val_data.npy", data_dir / "val_index.json", augment=False, crop_size=crop_size
    )
    test_path = data_dir / "test_data.npy"
    test = None
    if test_path.exists():
        test = EmphysemaDataset(
            test_path, data_dir / "test_index.json", augment=False, crop_size=crop_size
        )
    return train, val, test
