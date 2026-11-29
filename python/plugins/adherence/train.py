"""Training entry points for the inhaler adherence models.

Two models are trained from the same corpus directory:

``--task events``
    The log-mel event classifier (background / activation / inhalation /
    exhalation). Its headline metric is the macro F1 over the four classes
    on held-out subjects.

``--task technique``
    The peak-inspiratory-flow regressor. Its headline metric is the mean
    absolute error in litres per minute on held-out participants.

Both runs checkpoint every epoch and resume automatically from the newest
``latest.pt`` in the run directory.

    python -m plugins.adherence.train --task events
    python -m plugins.adherence.train --task technique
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

from plugins.adherence.dataset import (  # noqa: E402
    AdherenceEventDataset,
    build_event_datasets,
    build_technique_datasets,
)
from plugins.adherence.model import (  # noqa: E402
    EVENT_NAMES,
    AdherenceEventModel,
    InhalerTechniqueModel,
    compute_event_loss,
    compute_technique_loss,
)
from plugins.base.trainer import BaseTrainer, TrainConfig  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("adherence.train")


class EventTrainer(BaseTrainer):
    """Event classification with confusion-matrix metrics."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.device) if class_weights is not None else None
        self._confusion = np.zeros((len(EVENT_NAMES), len(EVENT_NAMES)), dtype=np.int64)

    def compute_loss(self, batch: Dict):
        logits = self.model(batch["sample"])
        loss, _ = compute_event_loss(logits, batch["label"], class_weights=self.class_weights)
        with torch.no_grad():
            predictions = logits.argmax(dim=1)
        self._confusion += _confusion_matrix(batch["label"], predictions, len(EVENT_NAMES))
        return loss, {"loss_value": float(loss.detach().item())}

    def validate(self, epoch: int = 0) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        self._confusion = np.zeros((len(EVENT_NAMES), len(EVENT_NAMES)), dtype=np.int64)
        metrics = super().validate(epoch)
        metrics.update(_confusion_metrics(self._confusion))
        metrics["macro_f1"] = float(np.mean([metrics[f"f1_{name}"] for name in EVENT_NAMES]))
        return metrics


class TechniqueTrainer(BaseTrainer):
    """Peak-inspiratory-flow regression."""

    def compute_loss(self, batch: Dict):
        prediction = self.model(batch["sample"]).squeeze(-1)
        loss, _ = compute_technique_loss(prediction, batch["label"])
        return loss, {"loss_value": float(loss.detach().item())}

    def validate(self, epoch: int = 0) -> Dict[str, float]:
        """Validation in litres per minute - the unit the report uses."""
        if self.val_loader is None:
            return {}
        self.model.eval()
        errors: List[tuple] = []
        losses: List[float] = []
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                with self._autocast():
                    prediction = self.model(batch["sample"]).squeeze(-1)
                    loss, _ = compute_technique_loss(prediction, batch["label"])
                losses.append(float(loss.detach().item()))
                predicted_flow = torch.exp(prediction.float())
                true_flow = torch.exp(batch["label"].float())
                errors.extend(
                    zip(
                        (predicted_flow - true_flow).abs().cpu().numpy().tolist(),
                        true_flow.cpu().numpy().tolist(),
                    )
                )
        metrics: Dict[str, float] = {"loss": float(np.mean(losses)) if losses else 0.0}
        if errors:
            absolute = np.array([e for e, _ in errors])
            truth = np.array([v for _, v in errors])
            metrics["mae_lpm"] = float(absolute.mean())
            metrics["rmse_lpm"] = float(np.sqrt((absolute**2).mean()))
            metrics["within_20_percent"] = float(
                np.mean(absolute <= 0.2 * np.maximum(truth, 1e-6))
            )
            variance = float(truth.var())
            metrics["r2"] = (
                float(1.0 - (absolute**2).mean() / variance) if variance > 1e-9 else 0.0
            )
        return metrics


def _confusion_matrix(
    truth: torch.Tensor, prediction: torch.Tensor, classes: int
) -> np.ndarray:
    t = truth.flatten().to(torch.int64).cpu().numpy()
    p = prediction.flatten().to(torch.int64).cpu().numpy()
    counts = np.bincount(t * classes + p, minlength=classes * classes)
    return counts.reshape(classes, classes).astype(np.int64)


def _confusion_metrics(confusion: np.ndarray) -> Dict[str, float]:
    """Per-class precision, recall and F1 plus the accuracy."""
    metrics: Dict[str, float] = {}
    total = float(confusion.sum())
    metrics["accuracy"] = float(np.trace(confusion) / total) if total else 0.0
    for index, name in enumerate(EVENT_NAMES):
        tp = float(confusion[index, index])
        fp = float(confusion[:, index].sum() - tp)
        fn = float(confusion[index, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        metrics[f"precision_{name}"] = precision
        metrics[f"recall_{name}"] = recall
        metrics[f"f1_{name}"] = f1
    return metrics


def _event_class_weights(dataset, power: float = 0.5) -> torch.Tensor:
    """Inverse-frequency weights over the training histogram.

    ``power`` interpolates between uniform weights (0.0) and full inverse
    frequency (1.0). The rare *activation* class needs a higher weight than
    the square root gives, otherwise the model calls every short click an
    actuation.
    """
    labels = np.asarray(dataset.base.labels(), dtype=np.int64)
    counts = np.bincount(labels, minlength=len(EVENT_NAMES)).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = (counts.sum() / (len(EVENT_NAMES) * counts)) ** power
    weights = weights / weights.mean()
    logger.info("event class weights (power %.2f): %s", power, weights.round(3).tolist())
    return torch.tensor(weights, dtype=torch.float32)


def _make_loader(dataset, config, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
        persistent_workers=config.num_workers > 0,
    )


def train_events(args, config: TrainConfig) -> Dict:
    data_dir = Path(args.data_dir) / "events"
    if not (data_dir / "train_data.npy").exists():
        logger.error("prepared corpus not found at %s", data_dir)
        return {}
    train_ds, val_ds, test_ds = build_event_datasets(
        data_dir, jitter_seconds=getattr(args, 'jitter', 0.3)
    )
    logger.info(
        "event dataset: %d train / %s val / %s test windows",
        len(train_ds),
        len(val_ds) if val_ds else 0,
        len(test_ds) if test_ds else 0,
    )
    model = AdherenceEventModel()
    logger.info("trainable parameters: %s", f"{model.trainable_parameters():,}")
    trainer = EventTrainer(
        config=config,
        model=model,
        train_loader=_make_loader(train_ds, config, True),
        val_loader=_make_loader(val_ds, config, False) if val_ds else None,
        checkpoint_manager=None,
        class_weights=_event_class_weights(train_ds, power=getattr(args, 'class_weight_power', 0.5)),
    )
    return trainer.run()


def train_technique(args, config: TrainConfig) -> Dict:
    data_dir = Path(args.data_dir) / "technique"
    if not (data_dir / "train_data.npy").exists():
        logger.error("prepared corpus not found at %s", data_dir)
        return {}
    train_ds, val_ds, test_ds = build_technique_datasets(data_dir)
    logger.info(
        "technique dataset: %d train / %s val / %s test inhalations",
        len(train_ds),
        len(val_ds) if val_ds else 0,
        len(test_ds) if test_ds else 0,
    )
    model = InhalerTechniqueModel()
    logger.info("trainable parameters: %s", f"{model.trainable_parameters():,}")

    trainer = TechniqueTrainer(
        config=config,
        model=model,
        train_loader=_make_loader(train_ds, config, True),
        val_loader=_make_loader(val_ds, config, False) if val_ds else None,
        checkpoint_manager=None,
    )
    return trainer.run()


def evaluate_checkpoint(
    checkpoint: Path, data_dir: Path, split: str = "test", device: str = "cpu"
) -> Dict[str, float]:
    """Evaluate a trained event model on a held-out split.

    The test split contains recordings of a subject that is in neither the
    training nor the validation set, so the numbers are the honest
    generalisation estimate of the model.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = AdherenceEventModel()
    model.load_state_dict(payload.get("model_state_dict", payload), strict=False)
    model.eval().to(device)

    dataset = AdherenceEventDataset(data_dir, split, augment=False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    confusion = np.zeros((len(EVENT_NAMES), len(EVENT_NAMES)), dtype=np.int64)
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["sample"])
            confusion += _confusion_matrix(batch["label"], logits.argmax(dim=1), len(EVENT_NAMES))
    metrics = _confusion_metrics(confusion)
    metrics["macro_f1"] = float(np.mean([metrics[f"f1_{name}"] for name in EVENT_NAMES]))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the inhaler adherence models")
    parser.add_argument("--task", choices=["events", "technique"], default="events")
    parser.add_argument(
        "--config",
        default=None,
        help="path to the YAML config (defaults to the config of the chosen task)",
    )
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data/processed/adherence"))
    parser.add_argument("--epochs", type=int, help="override the epoch count")
    parser.add_argument("--device", default=None, help="cuda | cpu | auto")
    parser.add_argument("--resume", default=None, choices=["auto", "never", "always"])
    parser.add_argument("--run-dir", default=None, help="explicit run directory")
    parser.add_argument("--limit-train", type=int, help="use only N training samples (smoke tests)")
    parser.add_argument(
        "--eval-checkpoint",
        default=None,
        help="evaluate a checkpoint on the test split and exit",
    )
    parser.add_argument(
        "--eval-split", default="test", help="split used by --eval-checkpoint"
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.3,
        help="how far (seconds) the event may move inside the training window",
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="0 = uniform class weights, 1 = full inverse frequency",
    )
    args = parser.parse_args()

    if args.config:
        config_path = args.config
    elif args.task == "events":
        config_path = str(PYTHON_ROOT / "plugins/adherence/config.yaml")
    else:
        config_path = str(PYTHON_ROOT / "plugins/adherence/config_technique.yaml")

    if args.eval_checkpoint:
        metrics = evaluate_checkpoint(
            Path(args.eval_checkpoint),
            Path(args.data_dir) / "events",
            split=args.eval_split,
            device=args.device or "cpu",
        )
        print(json.dumps(metrics, indent=2))
        return 0

    config = TrainConfig.from_yaml(config_path)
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

    if args.task == "events":
        summary = train_events(args, config)
    else:
        summary = train_technique(args, config)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
