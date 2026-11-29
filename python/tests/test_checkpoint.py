"""Tests for the mandatory checkpoint infrastructure.

These are the CI gate for the project's hard rule: *every* training run must
checkpoint, and a resumed run must continue exactly where it stopped - even
after ``kill -9``.
"""

from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base.checkpoint import (  # noqa: E402
    CheckpointManager,
    build_rng_state,
    config_hash,
    restore_rng_state,
)


class TinyModel(nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.fc = nn.Linear(width, 2)

    def forward(self, x):
        return self.fc(x)


def _make_manager(tmp_path: Path, **kwargs) -> CheckpointManager:
    return CheckpointManager(tmp_path / "run", max_keep=kwargs.pop("max_keep", 3), **kwargs)


def test_save_and_load_roundtrip(tmp_path):
    mgr = _make_manager(tmp_path)
    model = TinyModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    mgr.save(
        epoch=1,
        state={"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict()},
        metric=0.5,
        is_best=True,
    )

    payload = mgr.load_latest()
    assert payload is not None
    assert payload["epoch"] == 1
    assert payload["metric"] == pytest.approx(0.5)
    assert "rng_state" in payload
    assert payload["config_hash"]

    # Model weights survive the round trip.
    restored = TinyModel()
    restored.load_state_dict(payload["model_state_dict"])
    assert torch.allclose(restored.fc.weight, model.fc.weight)

    mgr.release()


def test_pointers_point_at_epoch_files(tmp_path):
    mgr = _make_manager(tmp_path)
    model = TinyModel()
    state = {"model_state_dict": model.state_dict()}

    mgr.save(epoch=1, state=state, metric=1.0)
    mgr.save(epoch=2, state=state, metric=0.4, is_best=True)
    mgr.save(epoch=3, state=state, metric=0.6)

    latest = mgr.resolve_pointer(mgr.latest_path)
    best = mgr.resolve_pointer(mgr.best_path)
    assert latest is not None and latest.name == "ep0003.pt"
    assert best is not None and best.name == "ep0002.pt"
    assert mgr.load_latest()["epoch"] == 3
    assert mgr.load_best()["metric"] == pytest.approx(0.4)

    mgr.release()


def test_prune_keeps_last_k_and_best(tmp_path):
    mgr = _make_manager(tmp_path, max_keep=2)
    model = TinyModel()
    state = {"model_state_dict": model.state_dict()}

    for epoch in range(1, 6):
        mgr.save(epoch=epoch, state=state, metric=float(epoch), is_best=(epoch == 2))

    names = sorted(p.name for p in mgr.list_epoch_files())
    # max_keep=2 plus the protected best checkpoint.
    assert names == ["ep0002.pt", "ep0004.pt", "ep0005.pt"]
    best = mgr.resolve_pointer(mgr.best_path)
    assert best is not None and best.exists()

    mgr.release()


def test_prune_keeps_the_best_checkpoint_of_a_relative_run(tmp_path, monkeypatch):
    """A run started from a relative directory keeps its best checkpoint.

    The epoch files are then listed under a relative path while a pointer
    resolves to an absolute one. The pruning used to compare the two as
    they were, which deleted the best checkpoint of every run that was
    started with a relative ``--run-dir`` and left a broken ``best.pt``
    behind.
    """
    monkeypatch.chdir(tmp_path)
    mgr = CheckpointManager(Path("relative-run"), max_keep=2, config={}, commit="test")
    model = TinyModel()
    state = {"model_state_dict": model.state_dict()}

    for epoch in range(1, 6):
        mgr.save(epoch=epoch, state=state, metric=float(epoch), is_best=(epoch == 2))

    names = sorted(p.name for p in mgr.list_epoch_files())
    assert names == ["ep0002.pt", "ep0004.pt", "ep0005.pt"]
    assert (tmp_path / "relative-run" / "checkpoints" / "ep0002.pt").exists()
    assert mgr.resolve_pointer(mgr.best_path) is not None
    assert mgr.load_best()["metric"] == pytest.approx(2.0)

    mgr.release()


def test_no_temp_files_left_behind(tmp_path):
    mgr = _make_manager(tmp_path)
    model = TinyModel()
    mgr.save(epoch=1, state={"model_state_dict": model.state_dict()}, metric=0.1)
    leftovers = [p.name for p in (mgr.ckpt_dir).iterdir() if p.suffix == ".tmp"]
    assert leftovers == []
    mgr.release()


def test_config_hash_changes_with_config():
    a = config_hash({"lr": 0.1}, commit="abc")
    b = config_hash({"lr": 0.2}, commit="abc")
    c = config_hash({"lr": 0.1}, commit="def")
    assert a != b
    assert a != c
    assert a == config_hash({"lr": 0.1}, commit="abc")


def test_rng_state_roundtrip():
    import random

    import numpy as np

    # Capture the state right after seeding, then draw the reference values.
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    state = build_rng_state()
    expected = (
        torch.rand(3).tolist(),
        random.random(),
        float(np.random.rand()),
    )

    # Perturb every RNG, then restore.
    torch.manual_seed(123)
    random.seed(123)
    np.random.seed(123)
    torch.rand(3)
    random.random()
    np.random.rand()

    restore_rng_state(state)
    got = (
        torch.rand(3).tolist(),
        random.random(),
        float(np.random.rand()),
    )
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])
    assert got[2] == pytest.approx(expected[2])


_KILL_SCRIPT = """
import os, sys
sys.path.insert(0, {python_root!r})
import torch, torch.nn as nn
from plugins.base.checkpoint import CheckpointManager

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

run_dir = {run_dir!r}
mgr = CheckpointManager(run_dir, max_keep=3)
model = Tiny()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
mgr.save(epoch=7, state={{"model_state_dict": model.state_dict(),
                        "optimizer_state_dict": opt.state_dict()}},
         metric=0.123, is_best=True)
mgr.release()
# Simulate an uncontrolled crash: no cleanup, no flush of pending writes.
os.kill(os.getpid(), 9)
"""


def test_checkpoint_survives_sigkill(tmp_path):
    run_dir = tmp_path / "run"
    script = _KILL_SCRIPT.format(python_root=str(REPO_ROOT / "python"), run_dir=str(run_dir))
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True)
    # The child dies from SIGKILL -> negative return code on POSIX.
    assert proc.returncode == -signal.SIGKILL or proc.returncode == 137

    mgr = CheckpointManager(run_dir, max_keep=3, use_lock=False)
    payload = mgr.load_latest()
    assert payload is not None
    assert payload["epoch"] == 7
    assert payload["metric"] == pytest.approx(0.123)
    assert mgr.resolve_pointer(mgr.best_path).name == "ep0007.pt"
    mgr.release()


def test_run_lock_is_exclusive(tmp_path):
    run_dir = tmp_path / "run"
    first = CheckpointManager(run_dir, use_lock=True)
    second = CheckpointManager(run_dir, use_lock=True)
    # The second manager must not be able to take the lock.
    assert first._lock is not None and first._lock.locked
    assert second._lock is None or not second._lock.locked
    first.release()
    third = CheckpointManager(run_dir, use_lock=True)
    assert third._lock is not None and third._lock.locked
    third.release()


def test_manifest_is_written(tmp_path):
    mgr = _make_manager(tmp_path)
    path = mgr.write_manifest({"model": "tiny"})
    data = json.loads(path.read_text())
    assert data["model"] == "tiny"
    assert data["config_hash"]
    mgr.release()
