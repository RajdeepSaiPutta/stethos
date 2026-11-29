"""Training entry point for the CT quantitative model.

    python -m plugins.ct_quant.train --config python/plugins/ct_quant/config.yaml

The run checkpoints every epoch and resumes automatically from the newest
``latest.pt`` in the run directory, so the command can be interrupted and
restarted at will.

The headline metric is the **clinical** one: the macro Dice over the four
parenchymal tissue classes, computed on the native 1 mm voxels by
thresholding the real HU inside the predicted lung mask. That is exactly
how LAV% and GG% are defined, so the number the model is judged by is the
number the report shows.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, str(_path))

from plugins.base.trainer import BaseTrainer, TrainConfig  # noqa: E402
from plugins.ct_quant.dataset import (  # noqa: E402
    EMPHYSEMA_HU,
    GROUND_GLASS_HU,
    NEGATIVE_KINDS,
    NO_LUNG_HU,
    NORMAL_HU,
    build_datasets,
    pool_hu,
)
from plugins.ct_quant.model import (  # noqa: E402
    TISSUE_NAMES,
    CTQuantModel,
    compute_loss,
    normalised_to_hu,
    tissue_from_hu,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ct_quant.train")

NUM_CLASSES = len(TISSUE_NAMES) - 1  # background is excluded from the classes


class CTQuantTrainer(BaseTrainer):
    """Lung segmentation + attenuation regression + tissue classification."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.device) if class_weights is not None else None

    def compute_loss(self, batch: Dict):
        mask_logits, hu_logits, tissue_logits = self.model(batch["sample"])
        loss, seg, tissue, hu_error = compute_loss(
            mask_logits,
            hu_logits,
            tissue_logits,
            batch["mask"],
            batch["hu"],
            batch["tissue"],
            class_weights=self.class_weights,
        )
        with torch.no_grad():
            mask_pred = (torch.sigmoid(mask_logits) > 0.5).float()
            dice = _soft_dice(mask_pred, batch["mask"])
        return loss, {
            "seg_loss": float(seg),
            "tissue_loss": float(tissue),
            "hu_loss": float(hu_error),
            "dice": float(dice),
        }

    def validate(self, epoch: int = 0) -> Dict[str, float]:
        """Validation on the native 1 mm grid - the clinical quantities.

        The tissue classes are produced by thresholding the **real** HU
        inside the predicted lung mask, exactly as a quantitative CT
        workstation does; the reference is the same thresholding inside the
        expert TotalSegmentator mask. The attenuation head is evaluated
        separately, as an auxiliary signal.
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        confusion = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
        head_confusion = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
        seg_confusion = np.zeros((2, 2), dtype=np.int64)
        total_loss = 0.0
        batches = 0
        hu_errors = []
        lav_errors = []
        gg_errors = []
        mean_hu_errors = []
        volume_errors = []
        negative_predicted = 0.0
        negative_total = 0.0
        predicted_per_kind: Dict[str, float] = {}
        total_per_kind: Dict[str, float] = {}

        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                with self._autocast():
                    mask_logits, hu_logits, tissue_logits = self.model(batch["sample"])
                    loss, _, _, _ = compute_loss(
                        mask_logits,
                        hu_logits,
                        tissue_logits,
                        batch["mask"],
                        batch["hu"],
                        batch["tissue"],
                        class_weights=self.class_weights,
                    )
                total_loss += float(loss.detach().item())
                batches += 1

                # --- the lung mask, up to the native 1 mm grid ------------
                mask_prob = torch.sigmoid(mask_logits.float())
                mask_full = F.interpolate(
                    mask_prob, scale_factor=(1, 2, 2), mode="trilinear", align_corners=False
                )[:, 0]
                predicted_lung = mask_full > 0.5
                true_lung = batch["lung"][:, 0] > 0
                seg_confusion += _bincount_2d(true_lung, predicted_lung, 2)

                # --- the false positives on the patches without lung ------
                # This is the failure mode that shows up at the volume
                # level: the sliding window sees the air around the
                # patient, and one false-positive window paints a whole
                # 96 mm cube as lung.  A patch that holds no lung at all
                # must come back with no lung at all.
                #
                # The count is kept per kind of negative, because the
                # three kinds fail differently: the air around the
                # patient is easy, the bowel gas is hard, and a model
                # that is good at the first and bad at the second looks
                # fine on the average.
                kinds = batch.get("negative_kind")
                for sample in range(true_lung.shape[0]):
                    if bool(true_lung[sample].any()):
                        continue
                    predicted_voxels = float(predicted_lung[sample].sum())
                    negative_predicted += predicted_voxels
                    negative_total += float(true_lung[sample].numel())
                    if kinds is None:
                        continue
                    code = int(kinds[sample])
                    kind = NEGATIVE_KINDS[code] if 0 <= code < len(NEGATIVE_KINDS) else "none"
                    predicted_per_kind[kind] = predicted_per_kind.get(kind, 0.0) + predicted_voxels
                    total_per_kind[kind] = total_per_kind.get(kind, 0.0) + float(
                        true_lung[sample].numel()
                    )

                # --- the clinical classes: threshold the real HU -----------
                hu = batch["hu_raw"][:, 0]
                predicted_labels = torch.where(
                    predicted_lung,
                    tissue_from_hu(hu),
                    torch.zeros_like(hu, dtype=torch.long),
                )
                true_labels = torch.where(
                    true_lung,
                    tissue_from_hu(hu),
                    torch.zeros_like(hu, dtype=torch.long),
                )
                confusion += _bincount_2d(true_labels, predicted_labels, NUM_CLASSES + 1)

                # The auxiliary classification head, for comparison. It
                # lives on the block grid, so it is brought back to 1 mm
                # before it is compared with the reference.
                head_pred = tissue_logits.argmax(dim=1, keepdim=True).float() + 1.0
                head_pred = F.interpolate(
                    head_pred, scale_factor=(1, 2, 2), mode="nearest"
                )[:, 0].long()
                head_pred = torch.where(
                    predicted_lung, head_pred, torch.zeros_like(head_pred)
                )
                head_confusion += _bincount_2d(true_labels, head_pred, NUM_CLASSES + 1)

                # --- the reported quantities -------------------------------
                for sample in range(hu.shape[0]):
                    pred_mask = predicted_lung[sample]
                    ref_mask = true_lung[sample]
                    if not bool(pred_mask.any()) or not bool(ref_mask.any()):
                        continue
                    values = hu[sample]
                    pred_values = values[pred_mask]
                    ref_values = values[ref_mask]
                    lav_errors.append(
                        abs(
                            100.0 * float((pred_values < EMPHYSEMA_HU).sum()) / pred_values.numel()
                            - 100.0 * float((ref_values < EMPHYSEMA_HU).sum()) / ref_values.numel()
                        )
                    )
                    gg_errors.append(
                        abs(
                            100.0
                            * float(
                                ((pred_values >= NORMAL_HU) & (pred_values < GROUND_GLASS_HU)).sum()
                            )
                            / pred_values.numel()
                            - 100.0
                            * float(
                                ((ref_values >= NORMAL_HU) & (ref_values < GROUND_GLASS_HU)).sum()
                            )
                            / ref_values.numel()
                        )
                    )
                    mean_hu_errors.append(
                        abs(float(pred_values.mean()) - float(ref_values.mean()))
                    )
                    # One 1 mm voxel is 1 mm^3 = 0.001 ml.
                    volume_errors.append(
                        abs(pred_values.numel() * 0.001 - ref_values.numel() * 0.001)
                    )

                # --- the auxiliary attenuation head ------------------------
                predicted_hu = normalised_to_hu(hu_logits.squeeze(1)).float()
                truth_hu = (batch["hu"].squeeze(1) * 1000.0) - 1000.0
                truth_lung_block = batch["mask"].squeeze(1) > 0.5
                selection = truth_lung_block
                if selection.any():
                    hu_errors.append(
                        (predicted_hu[selection] - truth_hu[selection]).abs().cpu().numpy()
                    )

        if batches == 0:
            return {}

        metrics = {"loss": total_loss / batches}
        metrics["seg_dice"] = _binary_dice(seg_confusion)
        for c in range(1, NUM_CLASSES + 1):
            metrics[f"dice_{TISSUE_NAMES[c]}"] = _class_dice(confusion, c)
            metrics[f"dice_{TISSUE_NAMES[c]}_head"] = _class_dice(head_confusion, c)
        # The headline metric: the mean Dice over the four tissue classes,
        # measured on the native 1 mm voxels.
        metrics["tissue_dice"] = float(
            np.mean([metrics[f"dice_{name}"] for name in TISSUE_NAMES[1:]])
        )
        # The checkpoint selection metric. The tissue Dice alone is not
        # enough: a model that paints the whole body as lung gets a
        # perfect tissue score on the false positives and hallucinates
        # three times the lung volume on a sliding-window run. The clinical
        # score therefore weighs the lung segmentation against the tissue
        # classification, so a false positive costs as much as a wrong
        # tissue label.
        #
        # The third term is the false-positive rate on the patches that
        # hold no lung at all. It is the patch-level version of the
        # volume-level failure: a model that answers "lung" on a patch of
        # bowel gas or of the air around the patient is wrong, and the
        # sliding window asks it about exactly that all day long.
        negative_fp_rate = negative_predicted / max(negative_total, 1.0)
        metrics["negative_fp_rate"] = float(negative_fp_rate)
        # The same rate for every kind of negative separately.  A kind
        # that was not in the validation set is left out, so a missing
        # number never looks like a perfect one.
        for kind, total in total_per_kind.items():
            if total <= 0:
                continue
            metrics[f"negative_fp_rate_{kind}"] = float(
                predicted_per_kind.get(kind, 0.0) / total
            )
        metrics["clinical_score"] = (
            0.4 * metrics["tissue_dice"]
            + 0.3 * metrics["seg_dice"]
            + 0.3 * (1.0 - negative_fp_rate)
        )
        if hu_errors:
            errors = np.concatenate(hu_errors)
            metrics["hu_mae"] = float(errors.mean())
            metrics["hu_rmse"] = float(np.sqrt((errors**2).mean()))
        if lav_errors:
            metrics["lav_mae"] = float(np.mean(lav_errors))
            metrics["gg_mae"] = float(np.mean(gg_errors))
            metrics["mean_hu_mae"] = float(np.mean(mean_hu_errors))
            metrics["volume_mae_ml"] = float(np.mean(volume_errors))
        return metrics


def _bincount_2d(
    truth: torch.Tensor, prediction: torch.Tensor, classes: int
) -> np.ndarray:
    """Confusion matrix (rows = truth, columns = prediction) for two tensors."""
    t = truth.flatten().to(torch.int64).cpu().numpy()
    p = prediction.flatten().to(torch.int64).cpu().numpy()
    indices = t * classes + p
    counts = np.bincount(indices, minlength=classes * classes)
    return counts.reshape(classes, classes).astype(np.int64)


def _soft_dice(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> float:
    dims = tuple(range(1, prediction.dim()))
    intersection = (prediction * target).sum(dims)
    denominator = prediction.sum(dims) + target.sum(dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return float(dice.mean().item())


def _binary_dice(confusion: np.ndarray, eps: float = 1e-9) -> float:
    """Dice for the binary lung mask (rows = truth, columns = prediction)."""
    tp = float(confusion[1, 1])
    fp = float(confusion[0, 1])
    fn = float(confusion[1, 0])
    return (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)


def _class_dice(confusion: np.ndarray, class_index: int, eps: float = 1e-9) -> float:
    """Dice of one tissue class in a multiclass confusion matrix."""
    tp = float(confusion[class_index, class_index])
    fp = float(confusion[:, class_index].sum() - tp)
    fn = float(confusion[class_index, :].sum() - tp)
    return (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)


def _tissue_labels_from_hu(values: np.ndarray) -> np.ndarray:
    """Vectorised version of the dataset's tissue-from-HU mapping."""
    labels = np.zeros(values.shape, dtype=np.int64)
    labels[values < EMPHYSEMA_HU] = 2
    labels[(values >= EMPHYSEMA_HU) & (values < NORMAL_HU)] = 1
    labels[(values >= NORMAL_HU) & (values < GROUND_GLASS_HU)] = 3
    labels[values >= GROUND_GLASS_HU] = 4
    return labels


def _class_weights(dataset, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Square-root inverse-frequency weights over the training histogram.

    Plain inverse frequency gives the emphysema class a weight of 28, which
    destabilises the cross entropy - the model then predicts emphysema
    everywhere and loses the normal class. The square root keeps the rare
    classes learnable without the explosion; the Dice term in the loss
    covers the rest.

    The histogram is expensive to compute (it reads the whole training
    memmap), so it is cached next to the corpus.
    """
    cache = Path(dataset.base.data_path).parent / "class_weights.json"
    if cache.exists():
        payload = json.loads(cache.read_text())
        weights = np.asarray(payload["weights"], dtype=np.float64)
        logger.info("tissue class weights (cached): %s", weights.round(3).tolist())
        return torch.tensor(weights, dtype=torch.float32)

    counts = np.zeros(num_classes, dtype=np.float64)
    for index in range(len(dataset)):
        hu = np.asarray(dataset.base[index]["sample"], dtype=np.float32)
        lung = np.asarray(dataset.masks[index]["sample"], dtype=bool)
        pooled = pool_hu(hu, lung)
        values = pooled[pooled > NO_LUNG_HU]
        tissue = _tissue_labels_from_hu(values)
        for value, frequency in zip(*np.unique(tissue, return_counts=True)):
            if 1 <= int(value) <= num_classes:
                counts[int(value) - 1] += float(frequency)
    counts[counts == 0] = 1.0
    weights = np.sqrt(counts.sum() / (num_classes * counts))
    weights = weights / weights.mean()
    logger.info("tissue class weights: %s", weights.round(3).tolist())
    try:
        cache.write_text(
            json.dumps({"weights": weights.tolist(), "counts": counts.tolist()}, indent=2)
        )
    except OSError:
        logger.warning("could not write the class-weight cache to %s", cache)
    return torch.tensor(weights, dtype=torch.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the CT quantitative model")
    parser.add_argument(
        "--config",
        default=str(PYTHON_ROOT / "plugins/ct_quant/config.yaml"),
        help="path to the YAML config",
    )
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data/processed/ct_quant"))
    parser.add_argument("--epochs", type=int, help="override the epoch count")
    parser.add_argument("--device", default=None, help="cuda | cpu | auto")
    parser.add_argument("--resume", default=None, choices=["auto", "never", "always"])
    parser.add_argument("--run-dir", default=None, help="explicit run directory")
    parser.add_argument("--limit-train", type=int, help="use only N training samples (smoke tests)")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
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
            "prepared corpus not found at %s - run scripts/prepare_ct_quant.py first", data_dir
        )
        return 1

    train_ds, val_ds, test_ds = build_datasets(data_dir)
    if args.limit_train:
        train_ds.base = train_ds.base.subset(range(min(args.limit_train, len(train_ds))))
    logger.info(
        "dataset: %d train / %s val / %s test patches",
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

    model = CTQuantModel(pretrained=True)
    logger.info("trainable parameters: %s", f"{model.trainable_parameters():,}")

    trainer = CTQuantTrainer(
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
