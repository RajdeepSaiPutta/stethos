#!/usr/bin/env python3
"""
Breath Sound Model Training Script
Trains CNN on log-mel spectrograms for ICBHI-style classification (normal, crackle, wheeze, both).
Saves checkpoint to python/models/breath_cnn.pt

The front end is the one the sidecar uses
-----------------------------------------

The spectrogram the model is trained on is produced by
``plugins.breath_audio.log_mel_spectrogram`` - the **same function** the
runtime calls. That is not tidiness; it is the only way to be sure the
model sees at inference what it saw at training.

An earlier version of this script built its own spectrogram with
``torchaudio``: a mel spectrogram and a decibel conversion, with no
``top_db`` cut-off and no normalisation of the dynamic range onto
``[0, 1]``. The runtime has always normalised onto ``[0, 1]``. The model
was therefore trained on decibel values in the range ``[-100, 0]`` and
served values in the range ``[0, 1]``, and the shipped ONNX answered
with a near-uniform distribution for every recording. Training now calls
the runtime front end, and ``tests/test_breath_audio.py`` asserts that
the two agree.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split, WeightedRandomSampler
from collections import Counter
import torchaudio
import torchaudio.transforms as T
import numpy as np
from tqdm import tqdm

from plugins.breath_audio import (
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    log_mel_spectrogram,
    resample,
)
from plugins.breath_model import CLASS_NAMES, NUM_CLASSES, BreathCNN

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
# The architecture lives in ``plugins/breath_model.py`` so that the
# training script and the exporter build the very same network.

TARGET_SR = SAMPLE_RATE
N_TIME = 128  # Fixed time dimension


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

class BreathDataset(Dataset):
    """
    Expects:
    data_dir/
      audio/              # .wav files
      labels.json         # {"filename.wav": {"label": 0-3, "patient_id": "..."}}

    A label may carry a ``"split"`` of ``"train"`` or ``"val"``. When
    the labels carry one, the split is used as it is; when they do not,
    the caller makes one. This matters for a corpus of real
    recordings: a split made by file measures how well the model knows
    a patient rather than how well it separates sounds, so the split
    has to be by patient.
    """
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        augments: bool = True,
        target_sr: int = TARGET_SR,
        n_mels: int = N_MELS,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        n_time: int = N_TIME,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.target_sr = target_sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_time = n_time

        # The front end is the runtime one, so its parameters are not
        # the trainer's to choose. A request that does not match it is
        # refused rather than silently ignored.
        for name, wanted, actual in (
            ("sample rate", target_sr, SAMPLE_RATE),
            ("mel bands", n_mels, N_MELS),
            ("FFT size", n_fft, N_FFT),
            ("hop", hop_length, HOP_LENGTH),
        ):
            if wanted != actual:
                raise ValueError(
                    f"the runtime front end uses {name}={actual}, but {wanted} was "
                    f"asked for: the model would be trained on a spectrogram the "
                    f"sidecar never produces"
                )

        labels_path = self.data_dir / "labels.json"
        if not labels_path.exists():
            raise FileNotFoundError(f"labels.json not found in {data_dir}")
        with open(labels_path) as f:
            self.labels = json.load(f)

        # When the labels carry a split, keep only the files of this
        # split. A file with no split at all belongs to every split, so
        # that a corpus without splits behaves as it always did.
        self.has_explicit_split = any(
            isinstance(label, dict) and "split" in label
            for label in self.labels.values()
        )
        if self.has_explicit_split:
            self.labels = {
                name: label
                for name, label in self.labels.items()
                if not isinstance(label, dict)
                or "split" not in label
                or label["split"] == split
            }

        self.audio_files = list(self.labels.keys())
        print(f"[{split}] Loaded {len(self.audio_files)} audio files")

        # Augmentations (specaugment style). They mask bands of the
        # spectrogram with silence, which in the normalised domain of
        # the runtime front end is the value 0.
        if augments and split == "train":
            self.freq_mask = T.FrequencyMasking(freq_mask_param=8)
            self.time_mask = T.TimeMasking(time_mask_param=10)
        else:
            self.freq_mask = None
            self.time_mask = None

    def _load_audio(self, fname: str) -> np.ndarray:
        """The samples of one recording, at the rate the model expects.

        The reader is the one the sidecar uses, so that a recording is
        turned into samples the same way in both places: mono, float32,
        resampled with the same filter.
        """
        from plugins.breath_audio import load_audio

        path = self.data_dir / "audio" / fname
        try:
            samples, rate = load_audio(path)
        except Exception:
            # Some corpora carry a RIFF header whose derived fields are
            # wrong; the runtime reader refuses those on purpose, but a
            # training corpus should not be lost to a malformed header.
            from scipy.io import wavfile

            rate, audio = wavfile.read(str(path))
            if audio.dtype == np.int16:
                samples = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32:
                samples = audio.astype(np.float32) / 2147483648.0
            else:
                samples = audio.astype(np.float32)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
        if rate != self.target_sr:
            samples = resample(samples, rate, self.target_sr)
        return np.ascontiguousarray(samples, dtype=np.float32)

    def _pad_or_crop(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [1, n_mels, time]
        t = spec.shape[2]
        if t > self.n_time:
            start = (t - self.n_time) // 2
            spec = spec[:, :, start:start + self.n_time]
        elif t < self.n_time:
            pad = self.n_time - t
            # The runtime front end maps the dynamic range onto [0, 1],
            # so silence is 0 here and not -80 dB.
            spec = F.pad(spec, (0, pad), mode='constant', value=0.0)
        return spec

    def __len__(self) -> int:
        return len(self.audio_files)

    def __getitem__(self, idx: int) -> Dict:
        fname = self.audio_files[idx]
        label = self.labels[fname]
        # label can be int or dict
        if isinstance(label, dict):
            target = label["label"]
        else:
            target = label

        samples = self._load_audio(fname)
        # The runtime front end, called directly: the model is trained on
        # the spectrogram it will be served.
        spec = torch.from_numpy(log_mel_spectrogram(samples))  # [1, n_mels, time]
        spec = self._pad_or_crop(spec)

        if self.freq_mask is not None and self.split == "train":
            spec = self.freq_mask(spec)
            spec = self.time_mask(spec)

        return {
            "spectrogram": spec.squeeze(0),  # [n_mels, n_time]
            "label": torch.tensor(target, dtype=torch.long),
            "fname": fname,
        }


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        focal = self.alpha * (1 - pt) ** self.gamma * ce
        return focal.mean()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    accum_steps: int = 1,
) -> float:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for i, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
        spec = batch['spectrogram'].to(device, non_blocking=True)  # [B, n_mels, n_time]
        target = batch['label'].to(device, non_blocking=True)

        spec = spec.unsqueeze(1)  # [B, 1, n_mels, n_time]

        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(spec)
            loss = criterion(logits, target)
            loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (i + 1) % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum_steps
        pred = logits.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return {
        "loss": total_loss / len(loader),
        "acc": correct / total,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    for batch in tqdm(loader, desc="Validating", leave=False):
        spec = batch['spectrogram'].to(device, non_blocking=True).unsqueeze(1)
        target = batch['label'].to(device, non_blocking=True)

        with torch.amp.autocast('cuda'):
            logits = model(spec)
            loss = criterion(logits, target)

        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
        all_preds.extend(pred.cpu().numpy())
        all_targets.extend(target.cpu().numpy())

    # Per-class accuracy
    from sklearn.metrics import classification_report
    report = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

    return {
        "loss": total_loss / len(loader),
        "acc": correct / total,
        "report": report,
    }


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, metrics: Dict, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pt"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }, path)
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Train BreathCNN for respiratory sound classification")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to dataset root (with audio/, labels.json)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="python/training_runs",
        help=(
            "Where to save the checkpoints. They stay out of "
            "'python/models' on purpose: that directory is what the "
            "installer ships, and the sidecar runs the ONNX graphs, not "
            "the checkpoints."
        ),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-time", type=int, default=N_TIME)
    parser.add_argument("--n-mels", type=int, default=N_MELS)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="where to train; 'auto' uses the GPU when there is one",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="how many processes load the audio",
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="sample the rare classes more often, so that a class with a "
        "few dozen examples is not drowned by the common one",
    )
    parser.add_argument(
        "--select-on",
        type=str,
        default="macro_f1",
        choices=["macro_f1", "accuracy"],
        help="what the best checkpoint is chosen on. Macro F1 is the "
        "honest measure for a corpus whose classes are not equally "
        "common: accuracy rewards a model that always answers the "
        "commonest class.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        if args.batch_size > 8:
            print(
                f"  note: the GPU has {torch.cuda.mem_get_info()[1] // (1024 * 1024)} MB "
                f"free; a batch of {args.batch_size} may not fit"
            )

    # Dataset
    full_ds = BreathDataset(args.data_dir, split="train", augments=True, n_time=args.n_time, n_mels=args.n_mels)

    if full_ds.has_explicit_split:
        # The corpus carries its own split, made by patient. It is used
        # as it is: a split made by file would let the validation set
        # hold recordings of the patients in the training set.
        train_ds = full_ds
        val_ds_clean = BreathDataset(
            args.data_dir, split="val", augments=False, n_time=args.n_time, n_mels=args.n_mels
        )
        print(f"Using the split of the corpus: {len(train_ds)} train, {len(val_ds_clean)} val")
    else:
        val_size = int(len(full_ds) * args.val_split)
        train_size = len(full_ds) - val_size
        train_ds, val_ds = random_split(
            full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed)
        )

        # Fresh val without augs
        val_ds_clean = BreathDataset(args.data_dir, split="val", augments=False, n_time=args.n_time, n_mels=args.n_mels)
        val_ds_clean.audio_files = [full_ds.audio_files[i] for i in val_ds.indices]

    sampler = None
    shuffle = True
    if args.balance_classes:
        counts = Counter()
        for name in train_ds.audio_files:
            label = full_ds.labels[name]
            target = label["label"] if isinstance(label, dict) else label
            counts[int(target)] += 1
        weights = []
        for name in train_ds.audio_files:
            label = full_ds.labels[name]
            target = label["label"] if isinstance(label, dict) else label
            weights.append(1.0 / max(1, counts[int(target)]))
        sampler = WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )
        shuffle = False
        print(
            "Balanced sampling: "
            + ", ".join(
                f"{CLASS_NAMES[index]}={counts[index]}" for index in sorted(counts)
            )
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds_clean,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Model
    model = BreathCNN(num_classes=NUM_CLASSES).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = FocalLoss(alpha=0.25, gamma=2.0).to(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = 0.0
    best_acc = 0.0

    print(f"\nTraining for {args.epochs} epochs...")
    print(f"Train: {len(train_ds)}, Val: {len(val_ds_clean)}\n")
    print(f"Selecting the best checkpoint on {args.select_on}\n")

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_metrics = train_epoch(model, train_loader, optimizer, scaler, criterion, device, args.accum_steps)
        print(f"Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['acc']:.4f}")

        val_metrics = validate(model, val_loader, criterion, device)
        macro_f1 = val_metrics['report'].get('macro avg', {}).get('f1-score', 0.0)
        print(
            f"Val:   loss={val_metrics['loss']:.4f}, acc={val_metrics['acc']:.4f}, "
            f"macro F1={macro_f1:.4f}"
        )
        for cls in CLASS_NAMES:
            if cls in val_metrics['report']:
                print(f"  {cls}: precision={val_metrics['report'][cls]['precision']:.3f}, recall={val_metrics['report'][cls]['recall']:.3f}, f1={val_metrics['report'][cls]['f1-score']:.3f}")

        scheduler.step()

        score = macro_f1 if args.select_on == 'macro_f1' else val_metrics['acc']
        if score > best_score:
            best_score = score
            best_acc = val_metrics['acc']
            save_checkpoint(model, optimizer, epoch, val_metrics, out_dir, "breath_cnn_best")

        save_checkpoint(model, optimizer, epoch, val_metrics, out_dir, "breath_cnn_latest")

    print(f"\nTraining complete. Best {args.select_on}: {best_score:.4f} (accuracy {best_acc:.4f})")
    print(f"Checkpoints in: {out_dir}")


if __name__ == "__main__":
    main()