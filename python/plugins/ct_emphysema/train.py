"""Training entry point for the CT emphysema model.

    python -m plugins.ct_emphysema.train --config python/plugins/ct_emphysema/config.yaml

The run checkpoints every epoch and resumes automatically from the newest
``latest.pt`` in the run directory, so the command can be interrupted and
restarted at will.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PYTHON_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.trainer import BaseTrainer, TrainConfig  # noqa: E402
from plugins.ct_emphysema.dataset import build_datasets  # noqa: E402
from plugins.ct_emphysema.model import PATTERN_NAMES, SEVERITY_MAX, EmphysemaModel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ct_emphysema.train")


class EmphysemaTrainer(BaseTrainer):
    """Subtype classification + severity regression on frozen DenseNet121."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.device) if class_weights is not None else None

    def compute_loss(self, batch):
        from plugins.ct_emphysema.model import compute_loss

        logits, severity = self.model(batch["sample"])
        labels = batch["label"]
        severity_targets = batch["severity"] / SEVERITY_MAX
        loss, cls_loss, reg_loss = compute_loss(
            logits,
            severity,
            labels,
            severity_targets,
            class_weights=self.class_weights,
        )
        with torch.no_grad():
            accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        return loss, {
            "acc": accuracy,
            "cls_loss": float(cls_loss),
            "reg_loss": float(reg_loss),
            "sev_mae": float((severity - severity_targets).abs().mean().item()) * SEVERITY_MAX,
            "f1": _macro_f1(logits.argmax(dim=1).cpu().numpy(), labels.cpu().numpy()),
        }


def _macro_f1(pred: np.ndarray, target: np.ndarray, num_classes: int = 4) -> float:
    """Macro F1 that tolerates classes missing from the batch."""
    f1s = []
    for c in range(num_classes):
        tp = float(((pred == c) & (target == c)).sum())
        fp = float(((pred == c) & (target != c)).sum())
        fn = float(((pred != c) & (target == c)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _class_weights(dataset, num_classes: int = 4) -> torch.Tensor:
    labels = np.asarray([int(e.label) for e in dataset.base.entries])
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the CT emphysema model")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "python/plugins/ct_emphysema/config.yaml"),
        help="path to the YAML config",
    )
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data/processed/ct_emphysema"))
    parser.add_argument("--epochs", type=int, help="override the epoch count")
    parser.add_argument("--device", default=None, help="cuda | cpu | auto")
    parser.add_argument("--resume", default=None, choices=["auto", "never", "always"])
    parser.add_argument("--run-dir", default=None, help="explicit run directory")
    parser.add_argument("--limit-train", type=int, help="use only N training samples (smoke tests)")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    # Keep the run directory at the repository root regardless of the cwd the
    # trainer was started from.
    if not Path(config.output_dir).is_absolute():
        config.output_dir = str(REPO_ROOT / config.output_dir)
    if args.epochs:
        config.epochs = args.epochs
    if args.device:
        config.device = args.device
    if args.resume:
        config.resume = args.resume
    if args.run_dir:
        config.run_dir = args.run_dir

    data_dir = Path(args.data_dir)
    if not (data_dir / "train_data.npy").exists():
        logger.error(
            "prepared corpus not found at %s - run scripts/prepare_ct_emphysema.py first", data_dir
        )
        return 1

    train_ds, val_ds, test_ds = build_datasets(data_dir, crop_size=224)
    if args.limit_train:
        train_ds.base = train_ds.base.subset(range(min(args.limit_train, len(train_ds))))
    logger.info(
        "dataset: %d train / %d val / %s test samples",
        len(train_ds),
        len(val_ds),
        len(test_ds) if test_ds else 0,
    )

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
        persistent_workers=config.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
    )

    model = EmphysemaModel(pretrained=True)
    logger.info("trainable parameters: %s", f"{model.trainable_parameters():,}")

    # The trainer owns the checkpoint manager so that the run directory and
    # the checkpoints always agree (and so that a re-run resumes the newest
    # run instead of starting over).
    trainer = EmphysemaTrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_manager=None,
        class_weights=_class_weights(train_ds),
    )

    summary = trainer.run()
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
