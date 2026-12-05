"""Local model registry and lazy ONNX Runtime model manager.

Stethos ships every model inside the installer - there is no model hub and no
network access at runtime. The registry discovers what is installed on disk
and the manager keeps the GPU below a hard budget by loading models lazily and
evicting the least recently used ones.

Model layout::

    models/
      ct_quant_v1.onnx
      ct_quant_v1.json          <- metadata sidecar
      sleep_staging_v1.onnx
      sleep_staging_v1.json
      metadata.json             <- index of everything that is installed
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from plugins.base.accelerator import cuda_device_available, rocm_device_available
from plugins.base.export import json_safe

logger = logging.getLogger(__name__)

__all__ = ["ModelInfo", "ModelRegistry", "ModelManager"]

DEFAULT_VRAM_BUDGET_GB = 10.0
DEFAULT_IDLE_TTL_SECONDS = 300.0


def _version_key(version: str) -> Tuple[int, ...]:
    """Sort key for a version string: ``"2"`` → ``(2,)``, ``"2.1"`` → ``(2, 1)``."""
    parts = re.findall(r"\d+", str(version))
    return tuple(int(part) for part in parts) if parts else (0,)


@dataclass
class ModelInfo:
    """Description of one installed model."""

    name: str
    version: str
    path: Path
    metadata: Dict[str, Any] = field(default_factory=dict)
    vram_mb: int = 512
    input_names: List[str] = field(default_factory=list)
    output_names: List[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.name}_v{self.version}"

    def to_dict(self) -> Dict[str, Any]:
        # The index file is committed to the repository and shipped inside the
        # installer, so it must not leak absolute paths from the build machine.
        return {
            "name": self.name,
            "version": self.version,
            "key": self.key,
            "file": self.path.name,
            "vram_mb": self.vram_mb,
            "metadata": self.metadata,
            "input_names": self.input_names,
            "output_names": self.output_names,
        }


class ModelRegistry:
    """Discovers the models installed under a directory."""

    def __init__(self, model_dir: Path | str):
        self.model_dir = Path(model_dir)
        self._models: Dict[str, ModelInfo] = {}
        self.refresh()

    def refresh(self) -> Dict[str, ModelInfo]:
        """Rescan the model directory for ``<name>_v<version>.onnx`` files."""
        self._models.clear()
        if not self.model_dir.is_dir():
            return self._models

        for onnx_path in sorted(self.model_dir.glob("*.onnx")):
            stem = onnx_path.stem
            if "_v" not in stem:
                continue
            name, _, version = stem.rpartition("_v")
            if not name or not version:
                continue
            metadata: Dict[str, Any] = {}
            sidecar = onnx_path.with_suffix(".json")
            if sidecar.exists():
                try:
                    metadata = json.loads(sidecar.read_text())
                except json.JSONDecodeError:
                    logger.warning("Invalid metadata JSON: %s", sidecar)
            # A sidecar written by an older exporter can hold a value that
            # JSON cannot represent ("Infinity" for an open-ended band).
            # FastAPI refuses to serialise such a value, so the whole
            # /models endpoint would fail with a 500. The metadata is
            # sanitised here, at the boundary, so nothing downstream has
            # to think about it.
            metadata = json_safe(metadata)
            vram_mb = int(metadata.get("vram_mb", metadata.get("gpu_memory_mb", 512)))
            info = ModelInfo(
                name=name,
                version=version,
                path=onnx_path,
                metadata=metadata,
                vram_mb=vram_mb,
                input_names=list(metadata.get("input_names", [])),
                output_names=list(metadata.get("output_names", [])),
            )
            self._models[info.key] = info

        # Refresh the index file so the app can list the installed models.
        index_path = self.model_dir / "metadata.json"
        try:
            index_path.write_text(
                json.dumps(
                    {key: info.to_dict() for key, info in sorted(self._models.items())},
                    indent=2,
                    default=str,
                )
            )
        except OSError:
            logger.warning("Could not write %s", index_path)
        return self._models

    def get(self, key: str) -> Optional[ModelInfo]:
        return self._models.get(key)

    def latest(self, name: str) -> Optional[ModelInfo]:
        """The newest installed model of a family.

        A family is the part of the file name before the version, e.g.
        ``ct_quant`` for ``ct_quant_v1`` and ``ct_quant_v2``. When a
        model is re-trained, the new graph is installed next to the old
        one and the sidecar has to pick the newer one - but it still
        works when only the old one is installed.
        """
        candidates = [info for info in self._models.values() if info.name == name]
        if not candidates:
            return None
        return max(candidates, key=lambda info: _version_key(info.version))

    def list(self) -> List[ModelInfo]:
        return list(self._models.values())

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, key: str) -> bool:
        return key in self._models


class ModelManager:
    """Lazily loads ONNX sessions and keeps VRAM under a budget.

    * Models load on first use.
    * When the estimated VRAM of a new model would exceed the budget, the
      least recently used models are evicted (LRU) until it fits.
    * Models idle for longer than the TTL are evicted by :meth:`unload_idle`.
    * The CUDA execution provider is preferred; the CPU provider is always
      available as a fallback so the app still works without a GPU.
    """

    def __init__(
        self,
        model_dir: Path | str,
        vram_budget_gb: float = DEFAULT_VRAM_BUDGET_GB,
        idle_ttl_seconds: float = DEFAULT_IDLE_TTL_SECONDS,
        prefer_cuda: bool = True,
        only_cuda: bool = False,
        only_rocm: bool = False,
    ):
        self.registry = ModelRegistry(model_dir)
        self.vram_budget_bytes = int(vram_budget_gb * (1024**3))
        self.idle_ttl_seconds = idle_ttl_seconds
        self.prefer_cuda = prefer_cuda
        #: When set, only that GPU provider is used; the CPU provider
        #: stays available as the fallback.
        self.only_cuda = only_cuda
        self.only_rocm = only_rocm
        self._sessions: Dict[str, Any] = {}
        self._last_used: Dict[str, float] = {}
        self._lock = threading.RLock()
        self._estimated_bytes: Dict[str, int] = {}

    # -- providers ---------------------------------------------------------

    def _providers(self) -> List[Any]:
        """The execution providers to try, best first.

        ONNX Runtime names the AMD provider ``ROCMExecutionProvider``; the
        ROCm build of the sidecar has to ask for it explicitly, otherwise
        every model would silently fall back to the CPU.

        A provider is only asked for when the machine really has the
        device behind it. The provider list of ONNX Runtime says what
        was compiled in, and the CUDA build of the sidecar offers the
        CUDA provider on a laptop with no NVIDIA card. Asking for it
        there loads the provider library, fails the device query and
        falls back to the CPU - the fallback works, but the app asked
        for something the machine cannot give. The probe in
        :mod:`plugins.base.accelerator` asks the driver instead.
        """
        try:
            import onnxruntime as ort
        except ImportError:
            return ["CPUExecutionProvider"]
        available = ort.get_available_providers()
        providers: List[Any] = []
        if self.prefer_cuda:
            if (
                "CUDAExecutionProvider" in available
                and not self.only_rocm
                and cuda_device_available()
            ):
                providers.append(("CUDAExecutionProvider", {"device_id": 0}))
            if (
                "ROCMExecutionProvider" in available
                and not self.only_cuda
                and rocm_device_available()
            ):
                providers.append(("ROCMExecutionProvider", {"device_id": 0}))
        providers.append("CPUExecutionProvider")
        return providers

    # -- loading -----------------------------------------------------------

    def get(self, key: str) -> Any:
        """Return an inference session for ``key``, loading it if needed."""
        with self._lock:
            session = self._sessions.get(key)
            if session is not None:
                self._last_used[key] = time.time()
                return session

            info = self.registry.get(key)
            if info is None:
                raise KeyError(f"model not installed: {key}")

            needed = self._estimated_bytes.get(key, info.vram_mb * 1024 * 1024)
            self._make_room(needed, protect=key)

            import onnxruntime as ort

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = self._providers()
            if any(
                isinstance(provider, tuple) and provider[0] == "CUDAExecutionProvider"
                for provider in providers
            ):
                # The CUDA provider links against the CUDA runtime and
                # cuDNN by name. In a development checkout those libraries
                # live in the ``nvidia`` directory of site-packages, which
                # the dynamic loader does not search - so they are loaded
                # by their full path first. The frozen bundle does the
                # same thing in a PyInstaller runtime hook.
                from plugins.base.cuda_runtime import ensure_cuda_libraries_loaded

                ensure_cuda_libraries_loaded()
            session = ort.InferenceSession(str(info.path), options, providers=providers)
            self._sessions[key] = session
            self._last_used[key] = time.time()
            self._estimated_bytes[key] = needed
            logger.info(
                "Loaded model %s (%s) using %s",
                key,
                f"{info.vram_mb} MB",
                session.get_providers(),
            )
            return session

    def _make_room(self, needed: int, protect: Optional[str] = None) -> None:
        """Evict least-recently-used models until ``needed`` bytes fit."""
        if not self._sessions:
            return
        total = sum(self._estimated_bytes.get(k, 0) for k in self._sessions)
        while total + needed > self.vram_budget_bytes and self._sessions:
            victims = [k for k in self._sessions if k != protect]
            if not victims:
                break
            victim = min(victims, key=lambda k: self._last_used.get(k, 0.0))
            logger.info("Evicting %s to stay inside the VRAM budget", victim)
            self.unload(victim)
            total = sum(self._estimated_bytes.get(k, 0) for k in self._sessions)

    def unload(self, key: str) -> bool:
        """Unload a model and release its memory."""
        with self._lock:
            if key not in self._sessions:
                return False
            del self._sessions[key]
            self._last_used.pop(key, None)
            self._estimated_bytes.pop(key, None)
            # ONNX Runtime releases the device memory when the session is
            # garbage collected; there is no torch cache to empty.
            return True

    def unload_all(self) -> None:
        with self._lock:
            for key in list(self._sessions):
                self.unload(key)

    def unload_idle(self) -> List[str]:
        """Unload models that have been idle for longer than the TTL."""
        evicted: List[str] = []
        now = time.time()
        with self._lock:
            for key, last in list(self._last_used.items()):
                if now - last > self.idle_ttl_seconds:
                    if self.unload(key):
                        evicted.append(key)
        if evicted:
            logger.info("Unloaded idle model(s): %s", ", ".join(evicted))
        return evicted

    # -- introspection -----------------------------------------------------

    @property
    def loaded(self) -> List[str]:
        with self._lock:
            return list(self._sessions)

    @property
    def estimated_vram_mb(self) -> float:
        with self._lock:
            return sum(self._estimated_bytes.get(k, 0) for k in self._sessions) / (1024**2)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "installed": [info.to_dict() for info in self.registry.list()],
                "loaded": list(self._sessions),
                "estimated_vram_mb": round(self.estimated_vram_mb, 1),
                "vram_budget_mb": round(self.vram_budget_bytes / (1024**2), 1),
                "providers": self._providers(),
            }
