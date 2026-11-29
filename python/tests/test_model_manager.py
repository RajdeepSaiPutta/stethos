"""Tests for the local model registry and the lazy loading model manager."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base.model_manager import ModelManager, ModelRegistry  # noqa: E402


def _make_registry(tmp_path: Path) -> ModelRegistry:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    # Fake "onnx" files - the registry only inspects names and metadata.
    (model_dir / "ct_quant_v1.onnx").write_bytes(b"not-really-onnx")
    (model_dir / "ct_quant_v1.json").write_text(
        '{"version": "1", "vram_mb": 2048, "gpu_memory_mb": 2048}'
    )
    (model_dir / "sleep_staging_v1.onnx").write_bytes(b"not-really-onnx")
    (model_dir / "sleep_staging_v1.json").write_text('{"vram_mb": 1024}')
    (model_dir / "legacy_model.onnx").write_bytes(b"not-really-onnx")
    return ModelRegistry(model_dir)


def test_registry_discovers_versioned_models(tmp_path):
    registry = _make_registry(tmp_path)
    assert "ct_quant_v1" in registry
    assert "sleep_staging_v1" in registry
    # Unversioned files are ignored.
    assert "legacy_model" not in registry
    assert len(registry) == 2


def test_registry_reads_metadata(tmp_path):
    registry = _make_registry(tmp_path)
    info = registry.get("ct_quant_v1")
    assert info is not None
    assert info.vram_mb == 2048
    assert info.metadata["version"] == "1"


def test_registry_writes_index(tmp_path):
    _make_registry(tmp_path)
    index = tmp_path / "models" / "metadata.json"
    assert index.exists()
    import json

    data = json.loads(index.read_text())
    assert "ct_quant_v1" in data
    assert "sleep_staging_v1" in data


def test_registry_handles_missing_directory(tmp_path):
    registry = ModelRegistry(tmp_path / "does-not-exist")
    assert len(registry) == 0


def test_registry_finds_the_newest_model_of_a_family(tmp_path):
    """A re-trained model is installed next to the old one.

    The sidecar has to pick the newer graph, but it still has to work
    when only the old one is installed.
    """
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "ct_quant_v1.onnx").write_bytes(b"not-really-onnx")
    (model_dir / "ct_quant_v2.onnx").write_bytes(b"not-really-onnx")
    (model_dir / "ct_quant_v10.onnx").write_bytes(b"not-really-onnx")

    registry = ModelRegistry(model_dir)

    latest = registry.latest("ct_quant")
    assert latest is not None
    assert latest.key == "ct_quant_v10"
    assert registry.latest("sleep_staging") is None


def test_manager_budget_and_lru(tmp_path):
    _make_registry(tmp_path)
    manager = ModelManager(tmp_path / "models", vram_budget_gb=0.002)  # ~2 MB budget
    # Both models claim 1-2 GB, so only one can be resident at a time.
    manager._estimated_bytes["ct_quant_v1"] = 1024 * 1024
    manager._estimated_bytes["sleep_staging_v1"] = 1024 * 1024
    manager._sessions["ct_quant_v1"] = object()
    manager._last_used["ct_quant_v1"] = 1.0
    manager._sessions["sleep_staging_v1"] = object()
    manager._last_used["sleep_staging_v1"] = 2.0

    manager._make_room(1024 * 1024, protect="sleep_staging_v1")
    # The least recently used model was evicted.
    assert "ct_quant_v1" not in manager.loaded
    assert "sleep_staging_v1" in manager.loaded


def test_manager_unload_idle(tmp_path):
    _make_registry(tmp_path)
    manager = ModelManager(tmp_path / "models", idle_ttl_seconds=0.01)
    manager._sessions["ct_quant_v1"] = object()
    manager._last_used["ct_quant_v1"] = 0.0
    import time

    time.sleep(0.05)
    evicted = manager.unload_idle()
    assert "ct_quant_v1" in evicted
    assert manager.loaded == []


def test_manager_status(tmp_path):
    _make_registry(tmp_path)
    manager = ModelManager(tmp_path / "models")
    status = manager.status()
    assert status["vram_budget_mb"] == 10240.0
    assert len(status["installed"]) == 2
    assert status["loaded"] == []
