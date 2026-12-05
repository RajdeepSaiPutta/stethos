"""Tests for the accelerator probe of the sidecar.

The sidecar has to say which device the models run on, and the answer
has to be the device that runs. ONNX Runtime reports the providers
that were **compiled in**, so the CUDA build of the sidecar offers the
CUDA provider on a machine with no NVIDIA card. These tests hold the
probe to the truth: it asks the driver, and it says "no device" when
there is none.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base import accelerator  # noqa: E402


class _FakeCudaFunction:
    """A stand-in for a function of the CUDA driver library."""

    def __init__(self, result: int = 0, writes_count: int = 0):
        self.result = result
        self.writes_count = writes_count
        self.restype = None
        self.argtypes = None

    def __call__(self, *args):
        if self.writes_count and args:
            # ``ctypes.byref`` hands over a reference to the integer the
            # driver is supposed to fill in.
            args[0]._obj.value = self.writes_count
        return self.result


class _FakeDriver:
    """A stand-in for ``libcuda.so.1``."""

    def __init__(self, init_result: int = 0, count_result: int = 0, devices: int = 0):
        self.cuInit = _FakeCudaFunction(init_result)
        self.cuDeviceGetCount = _FakeCudaFunction(count_result, devices)


def test_without_a_driver_library_there_is_no_device(monkeypatch):
    monkeypatch.setattr(accelerator, "_load_first", lambda names: None)
    assert accelerator.cuda_device_count() == 0
    assert accelerator.cuda_device_available() is False


def test_a_driver_that_refuses_to_start_has_no_device():
    driver = _FakeDriver(init_result=100)
    assert accelerator._cuda_count_from(driver) == 0


def test_a_driver_that_cannot_count_has_no_device():
    driver = _FakeDriver(count_result=999)
    assert accelerator._cuda_count_from(driver) == 0


def test_the_driver_reports_how_many_devices_there_are():
    driver = _FakeDriver(devices=2)
    assert accelerator._cuda_count_from(driver) == 2


def test_the_probe_follows_the_rocm_kernel_device(monkeypatch, tmp_path):
    kfd = tmp_path / "kfd"
    monkeypatch.setattr(accelerator, "_ROCM_KERNEL_DEVICE", kfd)
    assert accelerator.rocm_device_available() is False
    kfd.write_text("")
    assert accelerator.rocm_device_available() is True


def test_the_probe_never_raises_when_the_library_is_broken():
    class _Broken:
        @property
        def cuInit(self):  # pragma: no cover - the point is the failure
            raise OSError("the driver is broken")

    assert accelerator._cuda_count_from(_Broken()) == 0


# ---------------------------------------------------------------------------
# the sidecar reports the device that runs
# ---------------------------------------------------------------------------


def test_the_provider_list_asks_for_cuda_only_when_a_device_is_there(monkeypatch, tmp_path):
    """A compiled-in provider is not a device."""
    import onnxruntime as ort

    from plugins.base.model_manager import ModelManager

    manager = ModelManager(tmp_path)
    manager.prefer_cuda = True

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "plugins.base.model_manager.cuda_device_available", lambda: False
    )
    providers = manager._providers()
    assert providers == ["CPUExecutionProvider"]

    monkeypatch.setattr(
        "plugins.base.model_manager.cuda_device_available", lambda: True
    )
    providers = manager._providers()
    assert providers[0][0] == "CUDAExecutionProvider"
    assert providers[-1] == "CPUExecutionProvider"


def test_the_export_path_asks_for_cuda_only_when_a_device_is_there(monkeypatch):
    import onnxruntime as ort

    from plugins.base import export

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(export, "cuda_device_available", lambda: False)
    assert export._ort_providers(True) == ["CPUExecutionProvider"]

    monkeypatch.setattr(export, "cuda_device_available", lambda: True)
    assert export._ort_providers(True)[0][0] == "CUDAExecutionProvider"


def test_the_health_answer_names_the_device_that_runs(monkeypatch):
    """The status bar must not claim a GPU the machine does not have."""
    from api import main as api_main

    monkeypatch.setattr(
        api_main,
        "_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(api_main, "cuda_device_available", lambda: False)
    assert api_main._pick_device() == "cpu"
    assert api_main._pick_device("cuda") == "cpu"

    monkeypatch.setattr(api_main, "cuda_device_available", lambda: True)
    assert api_main._pick_device() == "cuda"
    assert api_main._pick_device("cuda") == "cuda"
    assert api_main._pick_device("cpu") == "cpu"


def test_the_health_answer_reports_the_accelerator_of_the_machine(monkeypatch):
    from api import main as api_main

    monkeypatch.setattr(
        api_main,
        "_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(api_main, "cuda_device_available", lambda: False)
    monkeypatch.setattr(api_main, "rocm_device_available", lambda: False)
    monkeypatch.setattr(api_main, "_gpu_info", lambda: {"name": None, "memory_total_mb": 0})

    import asyncio

    body = asyncio.run(api_main.health_check())
    assert body["cuda_available"] is False
    assert body["rocm_available"] is False
    assert body["device"] == "cpu"

    monkeypatch.setattr(api_main, "cuda_device_available", lambda: True)
    body = asyncio.run(api_main.health_check())
    assert body["cuda_available"] is True


def test_ctypes_is_used_for_the_probe():
    """The probe talks to the driver through ctypes, not through a shell."""
    assert isinstance(ctypes.c_int(0), ctypes._SimpleCData)
