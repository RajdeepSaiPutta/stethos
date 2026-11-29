"""Datasets for the inhaler adherence models.

Both corpora are stored in the project's standard layout: a float16/float32
memmap plus a JSON index, one entry per sample.

* the **event** corpus holds 64 x 128 log-mel windows,
* the **technique** corpus holds 65-dimensional envelope feature vectors.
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

from plugins.adherence.audio import SAMPLE_RATE, log_mel  # noqa: E402
from plugins.base.memmap_dataset import MemmapDataset  # noqa: E402

__all__ = [
    "AdherenceEventDataset",
    "InhalerTechniqueDataset",
    "build_event_datasets",
    "build_technique_datasets",
]


class AdherenceEventDataset(Dataset):
    """Waveform windows with an event label.

    The corpus stores the raw 2 s waveform so that the augmentations can
    work on the signal itself: the event can be shifted inside the window
    (the actuator click is short and must not be recognised from one
    position only), the level can be changed and noise can be added.
    The log-mel spectrogram the network sees is computed on the fly.
    """

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        augment: bool = False,
        jitter_seconds: float = 0.3,
    ):
        self.base = MemmapDataset(
            Path(data_dir) / f"{split}_data.npy",
            Path(data_dir) / f"{split}_index.json",
            dtype=np.float16,
        )
        self.augment = augment
        self.jitter_seconds = float(jitter_seconds)

    def __len__(self) -> int:
        return len(self.base)

    def _augment(self, wave: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng()
        wave = wave.astype(np.float32)

        # Shift the event inside the window. The actuator click is short and
        # must not be recognised from one position only.
        if self.jitter_seconds > 0:
            limit = int(self.jitter_seconds * SAMPLE_RATE)
            shift = int(rng.integers(-limit, limit + 1))
            if shift != 0:
                wave = np.roll(wave, shift)
                if shift > 0:
                    wave[:shift] = 0.0
                else:
                    wave[shift:] = 0.0
        return wave

    @staticmethod
    def _augment_mel(mel: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng()
        mel = mel.astype(np.float32)

        # Gain: the microphone distance and the patient's voice vary.
        gain = float(rng.uniform(0.7, 1.3))
        mel = mel * gain

        # Additive noise (roughly -50 dB relative to the peak).
        if rng.random() < 0.5:
            mel = mel + rng.normal(0.0, 0.02, size=mel.shape).astype(np.float32)

        # SpecAugment-style time and frequency masking.
        if rng.random() < 0.5:
            width = int(rng.integers(4, 24))
            start = int(rng.integers(0, max(1, mel.shape[1] - width)))
            mel[:, start : start + width] = 0.0
        if rng.random() < 0.3:
            height = int(rng.integers(2, 8))
            start = int(rng.integers(0, max(1, mel.shape[0] - height)))
            mel[start : start + height, :] = 0.0

        # A small global offset (the recording level).
        mel = mel + float(rng.uniform(-0.05, 0.05))
        return np.clip(mel, 0.0, 1.0)

    def __getitem__(self, idx: int) -> Dict:
        item = self.base[idx]
        wave = np.asarray(item["sample"], dtype=np.float32)
        if self.augment:
            wave = self._augment(wave)
        mel = log_mel(wave)
        if self.augment:
            mel = self._augment_mel(mel)
        return {
            "sample": torch.from_numpy(mel)[None],
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
            "meta": item["meta"],
        }


class InhalerTechniqueDataset(Dataset):
    """Envelope features with the logarithm of the peak inspiratory flow."""

    def __init__(self, data_dir: Path | str, split: str = "train", augment: bool = False):
        self.base = MemmapDataset(
            Path(data_dir) / f"{split}_data.npy",
            Path(data_dir) / f"{split}_index.json",
            dtype=np.float32,
        )
        self.augment = augment

    def __len__(self) -> int:
        return len(self.base)

    def _augment(self, features: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng()
        # A small gain on the envelope peak: the microphone gain differs
        # between devices, and the log peak is the flow-carrying feature.
        jitter = float(rng.uniform(-0.05, 0.05))
        features = features.copy()
        features[0] += jitter
        # A little noise on the shape.
        features[1:] = features[1:] + rng.normal(0.0, 0.01, size=features.shape[0] - 1)
        return features.astype(np.float32)

    def __getitem__(self, idx: int) -> Dict:
        item = self.base[idx]
        features = np.asarray(item["sample"], dtype=np.float32)
        if self.augment:
            features = self._augment(features)
        clinical = np.asarray(item["clinical"], dtype=np.float32)
        target = float(clinical[0]) if clinical.size else 0.0
        return {
            "sample": torch.from_numpy(features),
            "label": torch.tensor(target, dtype=torch.float32),
            "meta": item["meta"],
        }


def build_event_datasets(
    data_dir: Path | str, jitter_seconds: float = 0.3
) -> Tuple[AdherenceEventDataset, Optional[AdherenceEventDataset], Optional[AdherenceEventDataset]]:
    """Train / validation / test event datasets."""
    data_dir = Path(data_dir)
    train = AdherenceEventDataset(data_dir, "train", augment=True, jitter_seconds=jitter_seconds)
    val = test = None
    if (data_dir / "val_data.npy").exists():
        val = AdherenceEventDataset(data_dir, "val", augment=False)
    if (data_dir / "test_data.npy").exists():
        test = AdherenceEventDataset(data_dir, "test", augment=False)
    return train, val, test


def build_technique_datasets(
    data_dir: Path | str,
) -> Tuple[
    InhalerTechniqueDataset,
    Optional[InhalerTechniqueDataset],
    Optional[InhalerTechniqueDataset],
]:
    """Train / validation / test technique datasets."""
    data_dir = Path(data_dir)
    train = InhalerTechniqueDataset(data_dir, "train", augment=True)
    val = test = None
    if (data_dir / "val_data.npy").exists():
        val = InhalerTechniqueDataset(data_dir, "val", augment=False)
    if (data_dir / "test_data.npy").exists():
        test = InhalerTechniqueDataset(data_dir, "test", augment=False)
    return train, val, test
