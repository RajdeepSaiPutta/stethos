"""Put the bundled CUDA libraries on the loader path.

The CUDA build of the sidecar ships the CUDA 12 runtime and cuDNN 9 in
the ``nvidia`` directory of the bundle - the ``nvidia-*-cu12`` wheels put
one subdirectory per package there (``nvidia/cudnn/lib``,
``nvidia/cublas/lib``, ...). The ONNX Runtime CUDA provider links
against those libraries by name, and the dynamic loader only searches
``LD_LIBRARY_PATH`` and the system directories - which a one-file bundle
does not control.

The fix is to load the libraries explicitly, by their full path, with
``RTLD_GLOBAL`` *before* ONNX Runtime is imported. A library that is
already in the process satisfies a later ``DT_NEEDED`` entry by its
SONAME, so the provider finds them without the loader ever searching
the library path.

Setting ``LD_LIBRARY_PATH`` from inside the process would not work: the
loader reads it once, when the process starts.

The hook is a no-op on the CPU build: there is no ``nvidia`` directory
and nothing to load.

It is also a no-op on a machine that has no NVIDIA GPU. The CUDA build
of the sidecar carries the CUDA runtime whether the machine has a card
or not, and loading twenty-odd shared objects on a laptop that will
never use them costs startup time for nothing. The driver is asked
first, and the libraries are only loaded when there is a device to run
on.
"""

import os
import sys

# The bundled package is not on ``sys.path`` yet when the hook runs, so
# the bundle root is added before the import.
if getattr(sys, "frozen", False):
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and meipass not in sys.path:
        sys.path.insert(0, meipass)

try:
    from plugins.base.accelerator import cuda_device_available

    if cuda_device_available():
        from plugins.base.cuda_runtime import ensure_cuda_libraries_loaded

        ensure_cuda_libraries_loaded()
except Exception as exc:  # pragma: no cover - the fallback is best effort
    print(
        f"warning: the bundled CUDA libraries could not be preloaded ({exc})",
        file=sys.stderr,
    )
