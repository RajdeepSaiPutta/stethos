"""Dataset wrapper for the sleep staging memmap corpus.

The validation and test splits stay deterministic; the training split gets
physiologically plausible augmentations:

* random circular shift (models a small stage-boundary misalignment),
* random amplitude scaling (electrode impedance differences),
* additive Gaussian noise,
* channel dropout (a missing EOG or a detached electrode),
* time masking (a transient artefact / electrode pop).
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

__all__ = ["SleepDataset", "build_datasets"]


class SleepDataset(Dataset):
    """Wraps :class:`MemmapDataset` and returns augmented tensors."""

    def __init__(
        self,
        data_path: Path | str,
        index_path: Optional[Path | str] = None,
        augment: bool = False,
        channels: int = 3,
    ):
        self.base = MemmapDataset(data_path, index_path)
        self.augment = augment
        self.channels = channels

    def __len__(self) -> int:
        return len(self.base)

    def _augment(self, signal: torch.Tensor) -> torch.Tensor:
        rng = np.random.default_rng()
        # 1. random circular shift (up to +/- 2 s)
        shift = int(rng.integers(-200, 201))
        if shift:
            signal = torch.roll(signal, shifts=shift, dims=-1)

        # 2. random amplitude scaling
        scale = float(rng.uniform(0.8, 1.25))
        signal = signal * scale

        # 3. additive Gaussian noise
        noise = float(rng.uniform(0.0, 0.08))
        if noise > 0:
            signal = signal + torch.randn_like(signal) * noise

        # 4. channel dropout - one electrode goes flat
        if rng.random() < 0.1 and signal.shape[0] > 1:
            channel = int(rng.integers(0, signal.shape[0]))
            signal[channel] = 0.0

        # 5. time masking - a transient artefact
        if rng.random() < 0.3:
            length = int(rng.integers(20, 150))  # 0.2 - 1.5 s
            start = int(rng.integers(0, max(1, signal.shape[-1] - length)))
            signal[:, start : start + length] = 0.0

        return signal

    def __getitem__(self, idx: int) -> Dict:
        item = self.base[idx]
        signal = torch.from_numpy(np.asarray(item["sample"], dtype=np.float32))
        if signal.dim() == 1:
            signal = signal.unsqueeze(0)
        if self.augment:
            signal = self._augment(signal)
        return {
            "sample": signal,
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
            "meta": item["meta"],
        }


def build_datasets(
    data_dir: Path | str,
    channels: int = 3,
) -> Tuple[SleepDataset, Optional[SleepDataset], Optional[SleepDataset]]:
    """Build the train / validation / test datasets from a prepared corpus."""
    data_dir = Path(data_dir)
    train = SleepDataset(
        data_dir / "train_data.npy", data_dir / "train_index.json", augment=True, channels=channels
    )
    val = None
    test = None
    if (data_dir / "val_data.npy").exists():
        val = SleepDataset(
            data_dir / "val_data.npy", data_dir / "val_index.json", augment=False, channels=channels
        )
    if (data_dir / "test_data.npy").exists():
        test = SleepDataset(
            data_dir / "test_data.npy", data_dir / "test_index.json", augment=False, channels=channels
        )
    return train, val, test
