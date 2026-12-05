"""Ask the machine whether an accelerator is really there.

ONNX Runtime is built with one set of execution providers, and the list
it reports says what is **compiled in**, not what is **usable**. The
CUDA build of the sidecar reports ``CUDAExecutionProvider`` on a laptop
that has no NVIDIA card, and the ROCm build reports
``ROCMExecutionProvider`` on a machine that has no AMD card. Both are
true statements about the build and false statements about the machine.

The app has to tell the truth about this. The status bar names the
device the models run on, and the answer has to be the device that
runs, not the provider that was compiled in. So the two functions here
ask the driver:

* :func:`cuda_device_count` loads ``libcuda.so.1`` - the library the
  NVIDIA driver installs - and asks it how many devices it has.
* :func:`rocm_device_available` looks for ``/dev/kfd``, the kernel
  interface of the AMD driver, which only exists when an AMD GPU is
  present and its kernel module is loaded.

Both return "nothing here" when there is no driver, no device or no
library, and neither of them raises. A probe that fails is a machine
without an accelerator, not an error.

This matters for more than the status bar. The provider list of a
session decides where the inference runs, and asking ONNX Runtime for
the CUDA provider on a machine with no GPU is slow: the provider
library is loaded, the driver is initialised, the device query fails
and ONNX Runtime falls back to the CPU. The fallback works, but the
app asked for something the machine cannot give. The probe lets the
sidecar ask for the CPU provider on a CPU machine and for the CUDA
provider on a machine with an NVIDIA card.
"""

from __future__ import annotations

import ctypes
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = [
    "cuda_device_count",
    "cuda_device_available",
    "rocm_device_available",
]


#: The CUDA driver library, per platform. On Linux the driver installs
#: ``libcuda.so.1``; on Windows the same API lives in ``nvcuda.dll``.
_CUDA_DRIVER_LIBRARIES = ("libcuda.so.1", "nvcuda.dll")

#: The kernel interface of the AMD driver. It exists only when an AMD
#: GPU is present and the ``amdgpu`` module is loaded.
_ROCM_KERNEL_DEVICE = Path("/dev/kfd")


def _load_first(names: tuple) -> Optional[ctypes.CDLL]:
    """The first of ``names`` that the loader can open, or ``None``."""
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def cuda_device_count() -> int:
    """How many NVIDIA GPUs the driver reports.

    Returns 0 when there is no NVIDIA driver, no library to talk to it
    with, or no GPU in the machine. The driver is asked directly, with
    ``cuInit`` and ``cuDeviceGetCount``, so the answer is about the
    hardware and not about the build of ONNX Runtime.
    """
    driver = _load_first(_CUDA_DRIVER_LIBRARIES)
    if driver is None:
        return 0
    return _cuda_count_from(driver)


def _cuda_count_from(driver) -> int:
    """Ask an open CUDA driver library how many devices it has.

    The library is passed in so the question can be asked of a stand-in
    in the tests, without a driver and without a GPU.
    """
    try:
        cu_init = driver.cuInit
        cu_init.restype = ctypes.c_int
        cu_init.argtypes = [ctypes.c_uint]
        # Any non-zero return means the driver refused to initialise:
        # no driver, a driver that is too old, or a machine without a
        # GPU. There is nothing to count in that case.
        if cu_init(0) != 0:
            return 0

        cu_count = driver.cuDeviceGetCount
        cu_count.restype = ctypes.c_int
        cu_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        count = ctypes.c_int(0)
        if cu_count(ctypes.byref(count)) != 0:
            return 0
        return max(int(count.value), 0)
    except Exception as exc:  # pragma: no cover - depends on the driver
        logger.debug("The NVIDIA driver could not be queried: %s", exc)
        return 0


def cuda_device_available() -> bool:
    """True when this machine has an NVIDIA GPU the CUDA provider can use."""
    return cuda_device_count() > 0


def rocm_device_available() -> bool:
    """True when this machine has an AMD GPU the ROCm provider can use.

    The check is the kernel interface of the AMD driver. ``/dev/kfd`` is
    created by the ``amdgpu`` module when an AMD GPU is present, and it
    is the interface the ROCm runtime itself needs, so a machine that
    has it is a machine the ROCm provider can run on.
    """
    try:
        return _ROCM_KERNEL_DEVICE.exists()
    except OSError:  # pragma: no cover - unreadable /dev
        return False
