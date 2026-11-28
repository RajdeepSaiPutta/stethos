"""Shared training loop for every Stethos model.

The trainer is config driven so that adding a model means writing a config
plus a thin ``train.py``, not another copy of the loop. It implements the
project-wide training contract:

* frozen backbone + tiny head (trainable parameter budget is asserted)
* gradient accumulation (effective batch size without OOM)
* gradient checkpointing for 3D backbones
* fp16 with ``GradScaler`` (bf16 on CPU, fp32 fallback)
* cosine schedule with warmup, early stopping, best-metric tracking
* **checkpoint every epoch** and automatic resume from ``latest.pt``
* CSV + TensorBoard logging
* ``SIGTERM``/``SIGINT`` save the run before exiting
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = ["TrainConfig", "BaseTrainer", "build_optimizer", "build_scheduler"]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Configuration for a training run (YAML friendly)."""

    model_name: str = "model"
    epochs: int = 100
    batch_size: int = 1
    grad_accum: int = 16
    grad_checkpoint: bool = False
    precision: str = "fp16"  # fp32 | fp16 | bf16
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    scheduler: str = "cosine_warmup"
    warmup_epochs: int = 10
    min_lr: float = 1e-6
    early_stopping_patience: int = 0  # 0 disables early stopping
    early_stopping_min_delta: float = 1e-4
    checkpoint_every: int = 1
    val_every: int = 1
    max_trainable_params: int = 5_000_000
    seed: int = 42
    num_workers: int = 4
    pin_memory: bool = True
    output_dir: str = "runs"
    run_name: Optional[str] = None
    run_dir: Optional[str] = None
    resume: str = "auto"  # auto | never | always
    grad_clip: Optional[float] = None
    log_every: int = 20
    use_tensorboard: bool = True
    device: str = "auto"  # auto | cuda | cpu | mps
    metric: str = "val_loss"
    metric_mode: str = "min"  # min | max
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | str, **overrides: Any) -> "TrainConfig":
        """Load a YAML config file, applying keyword overrides on top."""
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"config at {path} must be a mapping")
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            logger.warning("Ignoring unknown config keys: %s", ", ".join(sorted(unknown)))
        raw = {k: v for k, v in raw.items() if k in known}
        raw.update(overrides)
        return cls(**raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------


def build_optimizer(
    params: Iterable[Any],
    config: TrainConfig,
) -> Any:
    """Build the configured optimizer."""
    import torch

    params = [p for p in params if p.requires_grad]
    name = config.optimizer.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            params, lr=config.lr, weight_decay=config.weight_decay, betas=tuple(config.betas)
        )
    if name == "adam":
        return torch.optim.Adam(
            params, lr=config.lr, weight_decay=config.weight_decay, betas=tuple(config.betas)
        )
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=config.lr, weight_decay=config.weight_decay, momentum=0.9
        )
    raise ValueError(f"unknown optimizer: {config.optimizer}")


def build_scheduler(optimizer: Any, config: TrainConfig) -> Any:
    """Build the LR schedule (cosine with warmup by default)."""
    import torch

    name = (config.scheduler or "none").lower()
    if name in ("none", "constant"):
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=0)

    warmup = max(0, int(config.warmup_epochs))
    total = max(1, int(config.epochs))
    min_ratio = (config.min_lr / config.lr) if config.lr > 0 else 0.0

    if name == "cosine_warmup":

        def lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            span = max(1, total - warmup)
            progress = min(1.0, float(epoch - warmup) / float(span))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total, eta_min=config.min_lr
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, total // 3), gamma=0.5)
    raise ValueError(f"unknown scheduler: {config.scheduler}")


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------


class BaseTrainer:
    """Config-driven training loop with mandatory checkpointing and resume.

    Subclasses implement :meth:`compute_loss` (and usually override
    :meth:`validate` for richer metrics). Everything else - scheduling,
    accumulation, checkpointing, logging, signals - is handled here.
    """

    def __init__(
        self,
        config: TrainConfig,
        model: Any,
        train_loader: Any,
        val_loader: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
        scaler: Any = None,
        device: Any = None,
        checkpoint_manager: Any = None,
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or self._pick_device(config.device)
        self.optimizer = optimizer or build_optimizer(model.parameters(), config)
        self.scheduler = scheduler or build_scheduler(self.optimizer, config)
        self.scaler = scaler if scaler is not None else self._build_scaler()
        self.checkpoint_manager = checkpoint_manager

        self.start_epoch = 1
        self.completed_epoch = 0
        self.best_metric = float("inf") if config.metric_mode == "min" else -float("inf")
        self.global_step = 0
        self.epochs_without_improvement = 0
        self.history: List[Dict[str, Any]] = []
        self._stop_requested = False
        self._csv_writer: Optional[csv.DictWriter] = None
        self._csv_file = None
        self._tb_writer = None
        self._jsonl_path: Optional[Path] = None
        self._resume_requested = False

        self._seed_everything(config.seed)
        self._assert_trainable_budget()
        self._enable_gradient_checkpointing()
        self.model.to(self.device)

    # -- setup helpers -----------------------------------------------------

    @staticmethod
    def _pick_device(requested: str):
        import torch

        if requested == "cpu":
            return torch.device("cpu")
        if requested == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
            return torch.device("cuda")
        if requested == "mps":
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _seed_everything(self, seed: int) -> None:
        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _assert_trainable_budget(self) -> None:
        budget = int(self.config.max_trainable_params)
        if budget <= 0:
            return
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "Model parameters: %s trainable / %s total (budget %s)",
            f"{trainable:,}",
            f"{total:,}",
            f"{budget:,}",
        )
        if trainable > budget:
            raise ValueError(
                f"trainable parameter budget exceeded: {trainable:,} > {budget:,}. "
                "Freeze the backbone or lower max_trainable_params."
            )

    def _enable_gradient_checkpointing(self) -> None:
        if not self.config.grad_checkpoint:
            return
        enabled = False
        if hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable()
                enabled = True
            except Exception:  # pragma: no cover - model specific
                logger.exception("gradient_checkpointing_enable failed")
        if not enabled and hasattr(self.model, "enable_gradient_checkpointing"):
            try:
                self.model.enable_gradient_checkpointing()
                enabled = True
            except Exception:  # pragma: no cover - model specific
                logger.exception("enable_gradient_checkpointing failed")
        logger.info("Gradient checkpointing: %s", "enabled" if enabled else "NOT available")

    def _build_scaler(self):
        import torch

        if self.device.type != "cuda":
            return None
        if self.config.precision.lower() not in ("fp16", "float16", "amp"):
            return None
        return torch.amp.GradScaler("cuda")

    def _autocast(self):
        import torch

        precision = self.config.precision.lower()
        if self.device.type == "cuda" and precision in ("fp16", "float16", "amp"):
            return torch.amp.autocast("cuda", dtype=torch.float16)
        if self.device.type == "cuda" and precision == "bf16":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if self.device.type == "cpu" and precision == "bf16":
            return torch.amp.autocast("cpu", dtype=torch.bfloat16)
        return torch.autocast(self.device.type, enabled=False)

    # -- hooks -------------------------------------------------------------

    def compute_loss(self, batch: Dict[str, Any]) -> Tuple[Any, Dict[str, float]]:
        """Return ``(loss, metrics)`` for one batch. Subclasses must implement."""
        raise NotImplementedError

    def on_epoch_end(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Optional hook after each epoch."""

    # -- run directory -----------------------------------------------------

    def resolve_run_dir(self) -> Path:
        """Pick the run directory, preferring an existing resumable run."""
        config = self.config
        output_root = Path(config.output_dir)
        if config.run_dir:
            return Path(config.run_dir)

        model_root = output_root / config.model_name
        if config.resume in ("auto", "always"):
            existing = self._find_latest_resumable_run(model_root)
            if existing is not None:
                logger.info("Resuming in existing run directory: %s", existing)
                return existing
            if config.resume == "always":
                raise RuntimeError(f"resume='always' but no run found under {model_root}")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = config.run_name or stamp
        return model_root / name

    @staticmethod
    def _find_latest_resumable_run(model_root: Path) -> Optional[Path]:
        if not model_root.is_dir():
            return None
        candidates = []
        for child in model_root.iterdir():
            if not child.is_dir():
                continue
            pointer = child / "latest.pt"
            if pointer.exists() or pointer.is_symlink():
                candidates.append(child)
        if not candidates:
            return None
        candidates.sort(key=lambda p: (p / "latest.pt").stat().st_mtime if (p / "latest.pt").exists() else 0)
        return candidates[-1]

    # -- logging -----------------------------------------------------------

    def _setup_logging(self, run_dir: Path) -> None:
        metrics_path = run_dir / "metrics.csv"
        self._csv_file = open(metrics_path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(
            self._csv_file, fieldnames=self._csv_fieldnames(), extrasaction="ignore"
        )
        if self._csv_file.tell() == 0:
            self._csv_writer.writeheader()
            self._csv_file.flush()

        # Full-fidelity log: every metric for every epoch, one JSON object per
        # line (the CSV keeps a stable, human-friendly column set).
        self._jsonl_path = run_dir / "metrics.jsonl"

        if self.config.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(run_dir / "tb"))
            except Exception:  # pragma: no cover - tensorboard optional
                logger.info("TensorBoard unavailable - CSV logging only")
                self._tb_writer = None

    @staticmethod
    def _csv_fieldnames() -> List[str]:
        return [
            "epoch",
            "train_loss",
            "val_loss",
            "lr",
            "global_step",
            "duration_s",
            "best_metric",
        ]

    def _log_row(self, row: Dict[str, Any]) -> None:
        self.history.append(row)
        if self._csv_writer is not None:
            self._csv_writer.writerow({key: row.get(key, "") for key in self._csv_fieldnames()})
            self._csv_file.flush()
        jsonl = getattr(self, "_jsonl_path", None)
        if jsonl is not None:
            with open(jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
        if self._tb_writer is not None:
            for key, value in row.items():
                if key == "epoch":
                    continue
                try:
                    self._tb_writer.add_scalar(key, float(value), row["epoch"])
                except (TypeError, ValueError):
                    continue
            self._tb_writer.flush()

    # -- checkpoint glue ---------------------------------------------------

    def _state_payload(self) -> Dict[str, Any]:
        from .checkpoint import SavedState

        return SavedState(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
        ).as_dict()

    def _save_checkpoint(self, epoch: int, metric: float, is_best: bool) -> None:
        if self.checkpoint_manager is None:
            return
        self.checkpoint_manager.save(
            epoch=epoch,
            state=self._state_payload(),
            metric=metric,
            is_best=is_best,
            metric_name=self.config.metric,
            global_step=self.global_step,
            best_metric=self.best_metric,
        )

    def _maybe_resume(self) -> None:
        if self.config.resume == "never" or self.checkpoint_manager is None:
            return
        payload = self.checkpoint_manager.load_latest(map_location=self.device)
        if payload is None:
            if self.config.resume == "always":
                raise RuntimeError("resume='always' but no checkpoint was found")
            logger.info("No checkpoint found - starting a fresh run")
            return

        import torch

        from .checkpoint import restore_rng_state

        if "model_state_dict" in payload:
            self.model.load_state_dict(payload["model_state_dict"], strict=False)
        if self.optimizer is not None and "optimizer_state_dict" in payload:
            try:
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            except Exception:  # pragma: no cover - defensive
                logger.exception("Could not restore optimizer state")
        if self.scheduler is not None and "scheduler_state_dict" in payload:
            try:
                self.scheduler.load_state_dict(payload["scheduler_state_dict"])
            except Exception:  # pragma: no cover - defensive
                logger.exception("Could not restore scheduler state")
        if self.scaler is not None and payload.get("scaler_state_dict"):
            try:
                self.scaler.load_state_dict(payload["scaler_state_dict"])
            except Exception:  # pragma: no cover - defensive
                logger.exception("Could not restore GradScaler state")

        restore_rng_state(payload.get("rng_state"))

        epoch = int(payload.get("epoch", 0))
        self.completed_epoch = epoch
        self.start_epoch = epoch + 1
        self.global_step = int(payload.get("global_step", 0))
        self.best_metric = float(payload.get("best_metric", self.best_metric))
        logger.info(
            "Resumed from epoch %d, best metric: %s",
            epoch,
            f"{self.best_metric:.6f}",
        )
        self._resume_requested = True

    def _install_signal_handlers(self) -> None:
        if self.checkpoint_manager is None:
            return

        def _save_on_signal(signum: int) -> None:
            metric = self.best_metric
            try:
                self._save_checkpoint(self.completed_epoch, metric, is_best=False)
            finally:
                self._stop_requested = True

        self.checkpoint_manager.install_signal_handlers(_save_on_signal)

    # -- epochs ------------------------------------------------------------

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch and return the averaged metrics."""
        self.model.train()
        accum = max(1, int(self.config.grad_accum))
        totals: Dict[str, float] = {}
        steps = 0
        start = time.time()

        self.optimizer.zero_grad(set_to_none=True)
        num_batches = len(self.train_loader) if hasattr(self.train_loader, "__len__") else None

        for step, batch in enumerate(self.train_loader):
            batch = self._to_device(batch)
            with self._autocast():
                loss, metrics = self.compute_loss(batch)
                scaled = loss / accum

            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()

            is_last = step == (num_batches - 1) if num_batches else False
            if (step + 1) % accum == 0 or is_last:
                if self.config.grad_clip:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    import torch

                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.config.grad_clip,
                    )
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            value = float(loss.detach().item()) if hasattr(loss, "detach") else float(loss)
            totals["loss"] = totals.get("loss", 0.0) + value
            for key, val in (metrics or {}).items():
                try:
                    totals[key] = totals.get(key, 0.0) + float(val)
                except (TypeError, ValueError):
                    continue
            steps += 1

            if self.config.log_every and steps % self.config.log_every == 0:
                logger.info(
                    "epoch %d | step %d/%s | loss %.5f | lr %.2e",
                    epoch,
                    steps,
                    num_batches if num_batches else "?",
                    value,
                    self.optimizer.param_groups[0]["lr"],
                )

        if steps == 0:
            return {"loss": 0.0, "duration_s": time.time() - start}
        out = {k: v / steps for k, v in totals.items()}
        out["duration_s"] = time.time() - start
        return out

    def validate(self, epoch: int = 0) -> Dict[str, float]:
        """Run validation and return the averaged metrics."""
        import torch

        if self.val_loader is None:
            return {}
        self.model.eval()
        totals: Dict[str, float] = {}
        steps = 0
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                with self._autocast():
                    loss, metrics = self.compute_loss(batch)
                value = float(loss.detach().item()) if hasattr(loss, "detach") else float(loss)
                totals["loss"] = totals.get("loss", 0.0) + value
                for key, val in (metrics or {}).items():
                    try:
                        totals[key] = totals.get(key, 0.0) + float(val)
                    except (TypeError, ValueError):
                        continue
                steps += 1
        if steps == 0:
            return {}
        return {k: v / steps for k, v in totals.items()}

    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        out: Dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                out[key] = value.to(self.device, non_blocking=True)
            else:
                out[key] = value
        return out

    # -- metric handling ---------------------------------------------------

    def _is_better(self, value: float) -> bool:
        if self.config.metric_mode == "max":
            return value > self.best_metric + self.config.early_stopping_min_delta
        return value < self.best_metric - self.config.early_stopping_min_delta

    # -- main loop ---------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Run the full training job. Returns a summary dictionary."""
        run_dir = self.resolve_run_dir()
        run_dir.mkdir(parents=True, exist_ok=True)

        if self.checkpoint_manager is None:
            from .checkpoint import CheckpointManager

            self.checkpoint_manager = CheckpointManager(
                run_dir, max_keep=5, config=self.config
            )
        self.checkpoint_manager.write_manifest(
            {
                "model": self.config.model_name,
                "device": str(self.device),
                "epochs": self.config.epochs,
            }
        )
        self.config.save(run_dir / "config.snapshot.json")

        self._setup_logging(run_dir)
        self._maybe_resume()
        self._install_signal_handlers()

        logger.info(
            "Training %s | device=%s | epochs %d-%d/%d | batch=%d accum=%d precision=%s",
            self.config.model_name,
            self.device,
            self.start_epoch,
            self.config.epochs,
            self.config.epochs,
            self.config.batch_size,
            self.config.grad_accum,
            self.config.precision,
        )

        stopped_early = False
        for epoch in range(self.start_epoch, self.config.epochs + 1):
            train_metrics = self.train_one_epoch(epoch)
            val_metrics: Dict[str, float] = {}
            if self.val_loader is not None and epoch % max(1, self.config.val_every) == 0:
                val_metrics = self.validate(epoch)

            lr = float(self.optimizer.param_groups[0]["lr"])
            row: Dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_metrics.get("loss", float("nan")),
                "val_loss": val_metrics.get("loss", float("nan")),
                "lr": lr,
                "global_step": self.global_step,
                "duration_s": round(train_metrics.get("duration_s", 0.0), 2),
            }
            for key, value in train_metrics.items():
                if key not in ("loss", "duration_s"):
                    row[f"train_{key}"] = value
            for key, value in val_metrics.items():
                if key != "loss":
                    row[f"val_{key}"] = value

            tracked_name = self.config.metric
            tracked_value = row.get(tracked_name)
            if tracked_value is None:
                tracked_value = row.get("val_loss", row.get("train_loss", float("nan")))
            is_best = False
            if tracked_value == tracked_value:  # not NaN
                if self._is_better(float(tracked_value)):
                    self.best_metric = float(tracked_value)
                    is_best = True
                    self.epochs_without_improvement = 0
                else:
                    self.epochs_without_improvement += 1

            row["best_metric"] = self.best_metric
            self._log_row(row)

            self.completed_epoch = epoch
            if epoch % max(1, self.config.checkpoint_every) == 0:
                self._save_checkpoint(epoch, float(tracked_value), is_best)
            else:
                # Still refresh latest so an interrupt never loses the epoch.
                self._save_checkpoint(epoch, float(tracked_value), is_best=False)

            if self.scheduler is not None:
                self.scheduler.step()

            self.on_epoch_end(epoch, row)
            logger.info(
                "Epoch %d/%d | train %.5f | val %s | best %.6f | %s",
                epoch,
                self.config.epochs,
                row["train_loss"],
                f"{row['val_loss']:.5f}" if row["val_loss"] == row["val_loss"] else "n/a",
                self.best_metric,
                "BEST" if is_best else "",
            )

            patience = int(self.config.early_stopping_patience)
            if patience > 0 and self.epochs_without_improvement >= patience:
                logger.info("Early stopping at epoch %d (no improvement for %d epochs)", epoch, patience)
                stopped_early = True
                break

            if self._stop_requested:
                logger.info("Stop requested - exiting after epoch %d", epoch)
                break

        summary = {
            "model": self.config.model_name,
            "run_dir": str(run_dir),
            "epochs_completed": self.completed_epoch,
            "best_metric": self.best_metric,
            "stopped_early": stopped_early,
            "global_step": self.global_step,
            "history": self.history,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        self._close_logging()
        return summary

    def _close_logging(self) -> None:
        if self._csv_file is not None:
            try:
                self._csv_file.close()
            except OSError:
                pass
            self._csv_file = None
        if self._tb_writer is not None:
            try:
                self._tb_writer.close()
            except Exception:  # pragma: no cover - defensive
                pass
            self._tb_writer = None
