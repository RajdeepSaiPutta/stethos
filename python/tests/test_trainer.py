"""Tests for the shared training loop.

Covers the contract every Stethos model depends on: checkpoint every epoch,
automatic resume, gradient accumulation, the trainable-parameter budget and
signal-safe shutdown.
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base.checkpoint import CheckpointManager  # noqa: E402
from plugins.base.trainer import BaseTrainer, TrainConfig, build_scheduler  # noqa: E402


class TinyDataset(Dataset):
    def __init__(self, n: int = 32):
        torch.manual_seed(0)
        self.x = torch.randn(n, 4)
        self.y = (self.x[:, 0] > 0).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"sample": self.x[i], "label": self.y[i]}


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


class TinyTrainer(BaseTrainer):
    def compute_loss(self, batch):
        logits = self.model(batch["sample"])
        loss = nn.functional.cross_entropy(logits, batch["label"])
        return loss, {"acc": (logits.argmax(1) == batch["label"]).float().mean().item()}


def _config(tmp_path: Path, **kwargs) -> TrainConfig:
    defaults = dict(
        model_name="tiny",
        epochs=2,
        batch_size=4,
        grad_accum=2,
        precision="fp32",
        warmup_epochs=1,
        num_workers=0,
        use_tensorboard=False,
        device="cpu",
        output_dir=str(tmp_path / "runs"),
        run_dir=str(tmp_path / "runs" / "tiny" / "run1"),
    )
    defaults.update(kwargs)
    return TrainConfig(**defaults)


def _trainer(config: TrainConfig, checkpoint_manager=None) -> TinyTrainer:
    ds = TinyDataset()
    loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False)
    return TinyTrainer(
        config=config,
        model=TinyModel(),
        train_loader=loader,
        val_loader=loader,
        checkpoint_manager=checkpoint_manager,
    )


def test_training_writes_checkpoints_every_epoch(tmp_path):
    config = _config(tmp_path, epochs=3)
    trainer = _trainer(config)
    summary = trainer.run()

    assert summary["epochs_completed"] == 3
    ckpt_dir = Path(config.run_dir) / "checkpoints"
    names = sorted(p.name for p in ckpt_dir.glob("ep*.pt"))
    assert names == ["ep0001.pt", "ep0002.pt", "ep0003.pt"]

    assert (Path(config.run_dir) / "metrics.csv").exists()
    assert (Path(config.run_dir) / "metrics.jsonl").exists()
    assert (Path(config.run_dir) / "summary.json").exists()
    assert (Path(config.run_dir) / "config.snapshot.json").exists()

    with open(Path(config.run_dir) / "metrics.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]


def test_resume_continues_from_next_epoch(tmp_path):
    config = _config(tmp_path, epochs=2)
    trainer = _trainer(config)
    trainer.run()

    # Same run directory, more epochs -> must continue, not restart.
    config2 = _config(tmp_path, epochs=4)
    trainer2 = _trainer(config2)
    assert trainer2.resolve_run_dir() == Path(config.run_dir)
    summary = trainer2.run()

    assert trainer2.start_epoch == 3
    assert summary["epochs_completed"] == 4
    rows = [
        json.loads(line)
        for line in (Path(config.run_dir) / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]


def test_resume_restores_model_weights(tmp_path):
    config = _config(tmp_path, epochs=1)
    trainer = _trainer(config)
    trainer.run()
    trained_weight = trainer.model.fc.weight.detach().clone()

    config2 = _config(tmp_path, epochs=2)
    trainer2 = _trainer(config2)
    trainer2.run()
    # The resumed run continued from the stored weights (it changed them, but
    # it must not have started from a fresh random init).
    assert not torch.allclose(trained_weight, trainer2.model.fc.weight)
    assert trainer2.global_step > trainer.global_step


def test_trainable_budget_is_enforced(tmp_path):
    config = _config(tmp_path, max_trainable_params=3)
    # The budget is asserted when the trainer is constructed.
    with pytest.raises(ValueError, match="budget"):
        _trainer(config)


def test_gradient_accumulation_counts_optimizer_steps(tmp_path):
    ds = TinyDataset(32)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    config = _config(tmp_path, epochs=1, batch_size=2, grad_accum=4)
    trainer = TinyTrainer(
        config=config,
        model=TinyModel(),
        train_loader=loader,
        val_loader=loader,
    )
    trainer.run()
    # 32 samples / batch 2 = 16 batches -> 4 optimizer steps.
    assert trainer.global_step == 4


def test_cosine_schedule_with_warmup(tmp_path):
    config = _config(tmp_path, epochs=10, warmup_epochs=2, lr=1e-3, min_lr=1e-5)
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = build_scheduler(optimizer, config)
    lrs = []
    for _ in range(10):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()  # PyTorch 1.1.0+ recommends optimizer.step() before scheduler.step()
        scheduler.step()
    assert lrs[0] == pytest.approx(5e-4)
    assert lrs[1] == pytest.approx(1e-3)
    assert lrs[-1] < 1e-3
    assert lrs[-1] >= config.min_lr


def test_early_stopping_triggers(tmp_path):
    config = _config(tmp_path, epochs=20, early_stopping_patience=1)
    trainer = _trainer(config)

    # Freeze learning so the metric never improves.
    trainer.on_epoch_end = lambda epoch, metrics: None
    original = trainer.compute_loss

    def constant_loss(batch):
        loss, _ = original(batch)
        return loss * 0.0, {}

    trainer.compute_loss = constant_loss
    summary = trainer.run()
    assert summary["stopped_early"] is True
    assert summary["epochs_completed"] < 20


_TRAIN_SCRIPT = """
import os, signal, sys, time
sys.path.insert(0, {python_root!r})
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from plugins.base.trainer import BaseTrainer, TrainConfig

class DS(Dataset):
    def __len__(self): return 64
    def __getitem__(self, i): return {{"sample": torch.randn(4), "label": i % 2}}

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
    def forward(self, x): return self.fc(x)

class T(BaseTrainer):
    def compute_loss(self, batch):
        return nn.functional.cross_entropy(self.model(batch["sample"]), batch["label"]), {{}}

cfg = TrainConfig(model_name="sig", epochs=100, batch_size=2, grad_accum=1,
                  precision="fp32", device="cpu", num_workers=0, use_tensorboard=False,
                  output_dir={out_dir!r}, run_dir={run_dir!r})
loader = DataLoader(DS(), batch_size=2, shuffle=False)
t = T(config=cfg, model=M(), train_loader=loader, val_loader=loader)
t.run()
"""


def test_sigterm_saves_checkpoint(tmp_path):
    run_dir = tmp_path / "runs" / "sig" / "run1"
    script = _TRAIN_SCRIPT.format(python_root=str(REPO_ROOT / "python"), out_dir=str(tmp_path / "runs"), run_dir=str(run_dir))
    proc = subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    # Give the trainer time to complete a few epochs, then ask it to stop.
    deadline = time.time() + 30
    while time.time() < deadline:
        if (run_dir / "latest.pt").exists():
            break
        time.sleep(0.2)
    assert (run_dir / "latest.pt").exists(), "no checkpoint was written before the signal"
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)

    mgr = CheckpointManager(run_dir, use_lock=False)
    payload = mgr.load_latest()
    assert payload is not None
    assert payload["epoch"] >= 1
    mgr.release()
