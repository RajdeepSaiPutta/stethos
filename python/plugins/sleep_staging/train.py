"""Training entry point for the sleep staging model.

    python -m plugins.sleep_staging.train --config python/plugins/sleep_staging/config.yaml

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
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.trainer import BaseTrainer, TrainConfig  # noqa: E402
from plugins.sleep_staging.dataset import build_datasets  # noqa: E402
from plugins.sleep_staging.model import (  # noqa: E402
    NUM_STAGES,
    STAGE_NAMES,
    SleepStagingModel,
    compute_loss,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sleep_staging.train")


class SleepTrainer(BaseTrainer):
    """Sleep staging with class-weighted cross entropy and exact epoch metrics."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.device) if class_weights is not None else None

    def compute_loss(self, batch: Dict):
        logits = self.model(batch["sample"])
        labels = batch["label"]
        loss, _ = compute_loss(logits, labels, class_weights=self.class_weights)
        with torch.no_grad():
            accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        return loss, {"accuracy": accuracy}

    def validate(self, epoch: int = 0) -> Dict[str, float]:
        """Validation with a confusion-matrix based metric set.

        The base implementation averages per-batch metrics, which biases the
        macro F1 because a batch rarely contains every stage. Collecting the
        full confusion matrix gives the exact macro F1, per-class F1, overall
        accuracy and Cohen's kappa - the metrics a sleep lab reports.
        """
        import torch

        if self.val_loader is None:
            return {}

        self.model.eval()
        confusion = np.zeros((NUM_STAGES, NUM_STAGES), dtype=np.int64)
        total_loss = 0.0
        batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                with self._autocast():
                    logits = self.model(batch["sample"])
                    loss, _ = compute_loss(
                        logits, batch["label"], class_weights=self.class_weights
                    )
                total_loss += float(loss.detach().item())
                batches += 1
                predictions = logits.argmax(dim=1).cpu().numpy()
                targets = batch["label"].cpu().numpy()
                for target, prediction in zip(targets, predictions):
                    confusion[int(target), int(prediction)] += 1

        if batches == 0:
            return {}

        metrics = {"loss": total_loss / batches}
        metrics.update(_confusion_metrics(confusion))
        return metrics


def _confusion_metrics(confusion: np.ndarray) -> Dict[str, float]:
    """Accuracy, macro F1, Cohen's kappa and per-class F1 from a confusion matrix."""
    total = int(confusion.sum())
    if total == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "kappa": 0.0}

    accuracy = float(np.trace(confusion)) / total
    f1s = []
    per_class = {}
    for c in range(confusion.shape[0]):
        tp = float(confusion[c, c])
        fp = float(confusion[:, c].sum() - tp)
        fn = float(confusion[c, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[f"f1_{STAGE_NAMES[c]}"] = f1

    # Cohen's kappa
    observed = accuracy
    row = confusion.sum(axis=1).astype(np.float64)
    col = confusion.sum(axis=0).astype(np.float64)
    expected = float((row / total * col / total).sum())
    kappa = (observed - expected) / (1 - expected) if expected < 1.0 else 0.0

    metrics = {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1s)),
        "kappa": float(kappa),
    }
    metrics.update(per_class)
    return metrics


def _class_weights(dataset, num_classes: int = NUM_STAGES) -> torch.Tensor:
    """Inverse-frequency weights over the training histogram."""
    labels = np.asarray([int(e.label) for e in dataset.base.entries])
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the sleep staging model")
    parser.add_argument(
        "--config",
        default=str(PYTHON_ROOT / "plugins/sleep_staging/config.yaml"),
        help="path to the YAML config",
    )
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data/processed/sleep_staging"))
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
            "prepared corpus not found at %s - run scripts/prepare_sleep.py first", data_dir
        )
        return 1

    train_ds, val_ds, test_ds = build_datasets(data_dir)
    if args.limit_train:
        train_ds.base = train_ds.base.subset(range(min(args.limit_train, len(train_ds))))
    logger.info(
        "dataset: %d train / %s val / %s test epochs",
        len(train_ds),
        len(val_ds) if val_ds else 0,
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
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory and torch.cuda.is_available(),
            persistent_workers=config.num_workers > 0,
        )

    model = SleepStagingModel()
    logger.info("trainable parameters: %s", f"{model.trainable_parameters():,}")

    trainer = SleepTrainer(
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
