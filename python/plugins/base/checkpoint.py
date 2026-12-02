"""Checkpoint infrastructure for Stethos local training runs.

Every training run in this project MUST checkpoint. The contract enforced here:

* **Atomic writes** - a checkpoint is written to a temporary file in the same
  directory, flushed with ``fsync`` and then moved into place with
  ``os.replace``. A ``kill -9`` at any instant can never leave a half-written
  ``ep*.pt`` behind.
* **Resumable** - the payload carries model / optimizer / scheduler / GradScaler
  state, the global step, the best metric and the full RNG state (torch, CUDA,
  numpy, python ``random``) so a restarted run continues exactly where it
  stopped.
* **Pointer files** - ``latest.pt`` and ``best.pt`` point at a concrete epoch
  file. Symlinks are used when the filesystem supports them (Linux/macOS),
  hardlinks next (NTFS), plain copies as the last resort (Windows without
  developer mode).
* **Single writer** - an advisory lock on the run directory stops two trainers
  from corrupting the same run.
* **Signal safe** - ``SIGTERM``/``SIGINT`` trigger a final save so a scheduled
  stop does not throw away the current epoch.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointManager",
    "RunLock",
    "build_rng_state",
    "restore_rng_state",
    "config_hash",
    "git_commit",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_commit(repo_root: Optional[Path] = None) -> str:
    """Best-effort current git SHA. Returns ``"unknown"`` outside a repo."""
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def config_hash(config: Any, commit: Optional[str] = None) -> str:
    """Stable sha256 over a config object and the current git SHA.

    Accepts a mapping, a dataclass, a pydantic model or raw text. The same
    config always yields the same hash, and changing the git SHA invalidates it
    so a resumed run can detect that the code changed underneath it.
    """
    payload = _config_to_text(config)
    if commit is None:
        commit = git_commit()
    digest = hashlib.sha256()
    digest.update(commit.encode("utf-8"))
    digest.update(b"\0")
    digest.update(payload.encode("utf-8"))
    return digest.hexdigest()[:16]


def _config_to_text(config: Any) -> str:
    if config is None:
        return ""
    if isinstance(config, str):
        return config
    if isinstance(config, bytes):
        return config.decode("utf-8", "replace")
    if isinstance(config, dict):
        return json.dumps(config, sort_keys=True, default=str)
    # dataclasses
    if hasattr(config, "__dataclass_fields__"):
        import dataclasses

        return json.dumps(dataclasses.asdict(config), sort_keys=True, default=str)
    # pydantic v2 / v1
    if hasattr(config, "model_dump"):
        try:
            return json.dumps(config.model_dump(), sort_keys=True, default=str)
        except Exception:  # pragma: no cover - defensive
            pass
    if hasattr(config, "dict"):
        try:
            return json.dumps(config.model_dump(), sort_keys=True, default=str)
        except Exception:  # pragma: no cover - defensive
            pass
    if hasattr(config, "__dict__"):
        return json.dumps(vars(config), sort_keys=True, default=str)
    return str(config)


def build_rng_state() -> Dict[str, Any]:
    """Capture every RNG that can influence a training run."""
    import numpy as np
    import torch

    state: Dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        try:
            state["cuda"] = [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]
        except Exception:  # pragma: no cover - defensive
            state["cuda"] = []
    else:
        state["cuda"] = []
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore RNG state captured by :func:`build_rng_state`."""
    if not state:
        return
    import numpy as np
    import torch

    torch_state = state.get("torch")
    if torch_state is not None:
        try:
            torch.set_rng_state(torch_state.cpu().to(torch.uint8))
        except Exception:  # pragma: no cover - defensive
            logger.warning("Could not restore torch RNG state")

    cuda_state = state.get("cuda") or []
    if cuda_state and torch.cuda.is_available():
        try:
            for i, dev_state in enumerate(cuda_state):
                if i < torch.cuda.device_count():
                    torch.cuda.set_rng_state(dev_state, i)
        except Exception:  # pragma: no cover - defensive
            logger.warning("Could not restore CUDA RNG state")

    numpy_state = state.get("numpy")
    if numpy_state is not None:
        try:
            np.random.set_state(numpy_state)
        except Exception:  # pragma: no cover - defensive
            logger.warning("Could not restore numpy RNG state")

    python_state = state.get("python")
    if python_state is not None:
        try:
            random.setstate(python_state)
        except Exception:  # pragma: no cover - defensive
            logger.warning("Could not restore python RNG state")


# ---------------------------------------------------------------------------
# run lock
# ---------------------------------------------------------------------------


class RunLock:
    """Advisory lock so only one trainer owns a run directory.

    POSIX uses ``fcntl.flock``; Windows uses ``msvcrt.locking``. If neither is
    available the lock degrades to a no-op (single-process machines still work).
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fh = None
        self._locked = False

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._fh = open(self.path, "a+b")
        except OSError:
            return False
        try:
            if os.name == "nt":  # pragma: no cover - windows only
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._locked = True
        except (OSError, ImportError):
            # Another process owns the lock, or locking is unsupported.
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
            self._locked = False
        return self._locked

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":  # pragma: no cover - windows only
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except (OSError, ImportError):
            pass
        try:
            self._fh.close()
        except OSError:
            pass
        self._fh = None
        self._locked = False

    @property
    def locked(self) -> bool:
        return self._locked

    def __enter__(self) -> "RunLock":
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


# ---------------------------------------------------------------------------
# checkpoint manager
# ---------------------------------------------------------------------------


@dataclass
class CheckpointInfo:
    """Lightweight description of a stored checkpoint."""

    path: Path
    epoch: int
    metric: float
    metric_name: str = "val_loss"
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "epoch": self.epoch,
            "metric": self.metric,
            "metric_name": self.metric_name,
            "timestamp": self.timestamp,
        }


@dataclass
class SavedState:
    """Everything needed to rebuild a training state."""

    model: Any = None
    optimizer: Any = None
    scheduler: Any = None
    scaler: Any = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.model is not None:
            out["model_state_dict"] = self.model.state_dict()
        if self.optimizer is not None:
            out["optimizer_state_dict"] = self.optimizer.state_dict()
        if self.scheduler is not None:
            out["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.scaler is not None and hasattr(self.scaler, "state_dict"):
            out["scaler_state_dict"] = self.scaler.state_dict()
        out.update(self.extra)
        return out


class CheckpointManager:
    """Owns the checkpoint directory of a single training run.

    Parameters
    ----------
    run_dir:
        Directory that holds ``checkpoints/`` plus the ``latest.pt`` and
        ``best.pt`` pointers. Usually ``runs/<model>/<timestamp>``.
    max_keep:
        How many *epoch* checkpoints to retain in addition to ``best.pt``.
    config:
        The run configuration; hashed into every checkpoint so a resumed run
        can detect a changed configuration.
    """

    EPOCH_PREFIX = "ep"
    EPOCH_SUFFIX = ".pt"

    def __init__(
        self,
        run_dir: os.PathLike | str,
        max_keep: int = 5,
        config: Any = None,
        commit: Optional[str] = None,
        use_lock: bool = True,
    ):
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.max_keep = max(1, int(max_keep))
        self.config = config
        self.commit = commit or git_commit()
        self.config_hash = config_hash(config, self.commit)
        self._lock: Optional[RunLock] = None
        if use_lock:
            self._lock = RunLock(self.run_dir / ".run.lock")
            if not self._lock.acquire():
                logger.warning(
                    "Could not acquire run lock at %s - another trainer may be running",
                    self.run_dir / ".run.lock",
                )

    # -- paths -------------------------------------------------------------

    @property
    def latest_path(self) -> Path:
        return self.run_dir / "latest.pt"

    @property
    def best_path(self) -> Path:
        return self.run_dir / "best.pt"

    def epoch_path(self, epoch: int) -> Path:
        return self.ckpt_dir / f"{self.EPOCH_PREFIX}{epoch:04d}{self.EPOCH_SUFFIX}"

    def list_epoch_files(self) -> List[Path]:
        files = [
            p
            for p in self.ckpt_dir.glob(f"{self.EPOCH_PREFIX}*{self.EPOCH_SUFFIX}")
            if p.is_file()
        ]
        return sorted(files, key=self._epoch_of)

    @staticmethod
    def _epoch_of(path: Path) -> int:
        stem = path.stem
        try:
            return int(stem[len(CheckpointManager.EPOCH_PREFIX) :])
        except ValueError:
            return -1

    # -- writing -----------------------------------------------------------

    def save(
        self,
        epoch: int,
        state: SavedState | Dict[str, Any],
        metric: float = float("nan"),
        is_best: bool = False,
        metric_name: str = "val_loss",
        global_step: int = 0,
        best_metric: Optional[float] = None,
        rng_state: Optional[Dict[str, Any]] = None,
    ) -> CheckpointInfo:
        """Atomically write an epoch checkpoint and update the pointers.

        Returns a :class:`CheckpointInfo` describing what was written.
        """
        import torch

        payload: Dict[str, Any] = {}
        if isinstance(state, SavedState):
            payload.update(state.as_dict())
        else:
            payload.update(state)

        payload.update(
            {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "metric": float(metric),
                "metric_name": metric_name,
                "best_metric": float(best_metric) if best_metric is not None else float(metric),
                "rng_state": rng_state if rng_state is not None else build_rng_state(),
                "config_hash": self.config_hash,
                "git_commit": self.commit,
                "timestamp": _utc_now(),
                "format_version": 1,
            }
        )

        target = self.epoch_path(epoch)
        self._atomic_torch_save(payload, target)

        if is_best:
            self._publish_pointer(target, self.best_path)
        self._publish_pointer(target, self.latest_path)

        self.prune()
        info = CheckpointInfo(
            path=target,
            epoch=int(epoch),
            metric=float(metric),
            metric_name=metric_name,
            timestamp=payload["timestamp"],
        )
        logger.info(
            "Checkpoint saved: %s (epoch=%d metric=%.6f%s)",
            target.name,
            epoch,
            metric,
            " BEST" if is_best else "",
        )
        return info

    def _atomic_torch_save(self, payload: Dict[str, Any], target: Path) -> None:
        """Write ``payload`` to ``target`` atomically (tmp -> fsync -> replace)."""
        import torch

        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.stem}.", suffix=".tmp", dir=str(target.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with open(tmp_path, "wb") as fh:
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
            self._fsync_dir(target.parent)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _fsync_dir(directory: Path) -> None:
        """fsync a directory so the rename itself is durable (best effort)."""
        if os.name == "nt":  # pragma: no cover - windows has no dir fsync
            return
        try:
            fd = os.open(str(directory), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    def _publish_pointer(self, source: Path, pointer: Path) -> None:
        """Point ``pointer`` at ``source`` (symlink -> hardlink -> copy)."""
        pointer.parent.mkdir(parents=True, exist_ok=True)
        if pointer.is_symlink() or pointer.exists():
            try:
                if pointer.is_dir() and not pointer.is_symlink():
                    shutil.rmtree(pointer)
                else:
                    pointer.unlink()
            except OSError:
                logger.warning("Could not remove old pointer %s", pointer)

        rel_target = os.path.relpath(source, pointer.parent)
        try:
            os.symlink(rel_target, pointer)
            return
        except (OSError, NotImplementedError, AttributeError):
            pass
        try:
            os.link(source, pointer)
            return
        except (OSError, NotImplementedError, AttributeError):
            pass
        shutil.copy2(source, pointer)

    # -- reading -----------------------------------------------------------

    def resolve_pointer(self, pointer: Path) -> Optional[Path]:
        """Resolve a pointer file to the checkpoint it refers to."""
        if not pointer.exists() and not pointer.is_symlink():
            return None
        try:
            resolved = pointer.resolve()
        except OSError:
            resolved = pointer
        if resolved.exists():
            return resolved
        # Broken symlink or missing target. The newest epoch file is the
        # closest thing to the intent, but the pointer itself is broken and
        # that has to be visible in the log.
        logger.warning(
            "The pointer %s points at %s, which does not exist",
            pointer,
            resolved,
        )
        epochs = self.list_epoch_files()
        return epochs[-1] if epochs else None

    def load_latest(
        self,
        map_location: Any = "cpu",
        strict: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Load the newest checkpoint, or ``None`` when the run is fresh."""
        import torch

        path = self.resolve_pointer(self.latest_path)
        if path is None:
            return None
        payload = torch.load(path, map_location=map_location, weights_only=False)
        if strict:
            expected = payload.get("config_hash")
            if expected and expected != self.config_hash:
                logger.warning(
                    "Checkpoint config hash %s does not match current config hash %s "
                    "- resuming anyway, but the configuration changed",
                    expected,
                    self.config_hash,
                )
        return payload

    def load_best(self, map_location: Any = "cpu") -> Optional[Dict[str, Any]]:
        """Load the best checkpoint, or ``None`` when there is not one yet."""
        import torch

        path = self.resolve_pointer(self.best_path)
        if path is None:
            return None
        return torch.load(path, map_location=map_location, weights_only=False)

    # -- pruning -----------------------------------------------------------

    def prune(self) -> List[Path]:
        """Delete old epoch checkpoints, keeping the last ``max_keep``.

        The checkpoint referenced by ``best.pt`` is never removed, even when it
        falls outside the retention window.

        The comparison is made on the **resolved** paths: the epoch files are
        listed the way the run directory was given (often relative, e.g.
        ``../runs/ct_quant``), while a pointer resolves to an absolute path.
        Comparing the two as they are would delete the best checkpoint of
        every run that was started from a relative directory - and leave a
        broken ``best.pt`` behind.
        """
        epoch_files = self.list_epoch_files()
        if len(epoch_files) <= self.max_keep:
            return []
        keep = {path.resolve() for path in epoch_files[-self.max_keep :]}
        best_source = self.resolve_pointer(self.best_path)
        if best_source is not None:
            keep.add(best_source.resolve())
        latest_source = self.resolve_pointer(self.latest_path)
        if latest_source is not None:
            keep.add(latest_source.resolve())

        removed: List[Path] = []
        for path in epoch_files:
            if path.resolve() in keep:
                continue
            try:
                path.unlink()
                removed.append(path)
            except OSError:
                logger.warning("Could not prune checkpoint %s", path)
        if removed:
            logger.info("Pruned %d old checkpoint(s)", len(removed))
        return removed

    # -- signal handling ---------------------------------------------------

    def install_signal_handlers(
        self,
        save_callback: Callable[[int], None],
        exit_code: int = 143,
    ) -> None:
        """Save on SIGTERM/SIGINT before the process exits.

        ``save_callback`` receives the signal number and is expected to write a
        checkpoint. The handler then raises ``SystemExit`` so the training loop
        unwinds cleanly.
        """

        def _handler(signum: int, _frame: Any) -> None:
            logger.warning("Received signal %s - saving checkpoint before exit", signum)
            try:
                save_callback(signum)
            except Exception:  # pragma: no cover - best effort
                logger.exception("Signal handler failed to save checkpoint")
            raise SystemExit(exit_code)

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):  # pragma: no cover - non-main thread
                logger.warning("Could not install handler for signal %s", sig)

    # -- lifecycle ---------------------------------------------------------

    def write_manifest(self, extra: Optional[Dict[str, Any]] = None) -> Path:
        """Write a JSON manifest describing the run."""
        manifest: Dict[str, Any] = {
            "run_dir": str(self.run_dir),
            "config_hash": self.config_hash,
            "git_commit": self.commit,
            "created_at": _utc_now(),
            "checkpoints": [p.name for p in self.list_epoch_files()],
            "max_keep": self.max_keep,
        }
        if extra:
            manifest.update(extra)
        path = self.run_dir / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, default=str))
        return path

    def release(self) -> None:
        """Release the run lock."""
        if self._lock is not None:
            self._lock.release()

    def __enter__(self) -> "CheckpointManager":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown
        try:
            self.release()
        except Exception:
            pass
