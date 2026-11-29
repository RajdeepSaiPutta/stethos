"""Make the CUDA libraries of the ``nvidia-*-cu12`` wheels findable.

The ONNX Runtime CUDA provider is a shared library that links against the
CUDA 12 runtime and cuDNN 9 by name. The dynamic loader only searches
``LD_LIBRARY_PATH`` and the system directories, and neither of them
contains the libraries that the ``nvidia-*-cu12`` wheels install into the
``nvidia`` directory of site-packages::

    site-packages/nvidia/cuda_runtime/lib/libcudart.so.12
    site-packages/nvidia/cublas/lib/libcublas.so.12
    site-packages/nvidia/cudnn/lib/libcudnn.so.9
    ...

There are two ways to fix that, and this module does both:

* In the frozen bundle the libraries are copied next to the application and
  a PyInstaller runtime hook (``runtime_hooks/cuda_libs.py``) calls
  :func:`ensure_cuda_libraries_loaded` before anything imports ONNX
  Runtime.
* In a development checkout the same call happens from the model manager
  right before the first session is created.

The libraries are loaded by their **full path** with ``RTLD_GLOBAL``. A
library that is already in the process satisfies a later ``DT_NEEDED``
entry by its SONAME, so the provider finds them without the loader ever
searching the library path. Setting ``LD_LIBRARY_PATH`` from inside the
process would not work - the loader reads it once, when the process
starts.

The module is a no-op when there is no ``nvidia`` directory: the CPU
build does not ship one, and neither does a machine with a system-wide
CUDA installation (where the libraries are already in the loader's
search path).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "cuda_library_directories",
    "load_cuda_libraries",
    "ensure_cuda_libraries_loaded",
]

#: The order the libraries are loaded in. A library that depends on
#: another one has to come after it: cuDNN needs cuBLAS and the CUDA
#: runtime, and the loader resolves a ``DT_NEEDED`` entry against the
#: libraries that are already in the process.
_LOAD_ORDER = (
    "cuda_runtime",
    "cublas",
    "cufft",
    "curand",
    "cuda_nvrtc",
    "nvjitlink",
    "cudnn",
)

#: Set once the libraries have been loaded, so the work happens once.
_LOADED = False


def _bundle_root() -> Path:
    """The directory the bundle was unpacked into."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


def _site_packages() -> List[Path]:
    """Every site-packages directory of this interpreter.

    The user site is only used when the interpreter does not run inside a
    virtual environment: inside a venv the user site is disabled, and
    the packages it holds belong to another installation.
    """
    directories: List[Path] = []
    try:
        import site

        directories.extend(Path(p) for p in site.getsitepackages())
        if getattr(site, "ENABLE_USER_SITE", True):
            user_site = site.getusersitepackages()
            if user_site:
                directories.append(Path(user_site))
    except Exception:  # pragma: no cover - depends on the interpreter
        pass
    return directories


def cuda_library_directories(root: Optional[Path] = None) -> List[Path]:
    """Every directory that holds the CUDA libraries of the wheels.

    The frozen bundle carries them in ``<bundle>/nvidia/<package>/lib``;
    a development checkout has the same layout inside site-packages.

    A package is taken from **one** directory only. The ``nvidia``
    directory holds the components of a whole CUDA library - cuDNN, for
    instance, is split into a graph, a heuristic, an ops and two engine
    libraries - and mixing components of two versions makes the library
    refuse to work ("cuDNN sublibrary version mismatch"). The first
    directory that offers a package wins, so the environment of the
    interpreter beats the user site.
    """
    candidates: List[Path] = []
    if root is not None:
        candidates.append(Path(root) / "nvidia")
    else:
        candidates.append(_bundle_root() / "nvidia")
        candidates.extend(path / "nvidia" for path in _site_packages())

    by_package: dict[str, Path] = {}
    for nvidia in candidates:
        if not nvidia.is_dir():
            continue
        for package in sorted(nvidia.iterdir()):
            lib = package / "lib"
            if lib.is_dir() and package.name not in by_package:
                by_package[package.name] = lib
    return list(by_package.values())


def _ordered(directories: Iterable[Path]) -> List[Path]:
    """Sort the directories into dependency order."""
    by_package: dict[str, List[Path]] = {}
    for directory in directories:
        by_package.setdefault(directory.parent.name, []).append(directory)

    ordered: List[Path] = []
    for package in _LOAD_ORDER:
        ordered.extend(by_package.get(package, []))
    for package, package_directories in by_package.items():
        if package not in _LOAD_ORDER:
            ordered.extend(package_directories)
    return ordered


def load_cuda_libraries(directories: Iterable[Path]) -> int:
    """Load every shared object of the directories; return how many loaded.

    A library that cannot be loaded is not fatal: it is either a helper
    the provider does not need, or a dependency that is already in the
    process. The provider falls back to the CPU if it really needs one of
    them.
    """
    loaded = 0
    for directory in _ordered(directories):
        try:
            entries = sorted(directory.glob("*.so*"))
        except OSError:  # pragma: no cover - unreadable directory
            continue
        for path in entries:
            if path.is_symlink() or not path.is_file():
                continue
            try:
                ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL)
                loaded += 1
            except Exception:
                continue
    return loaded


def ensure_cuda_libraries_loaded(root: Optional[Path] = None) -> int:
    """Load the bundled CUDA libraries once; return how many were loaded.

    Safe to call from anywhere: on a machine without the wheels it does
    nothing at all.
    """
    global _LOADED

    if _LOADED:
        return 0

    directories = cuda_library_directories(root)
    if not directories:
        return 0

    loaded = load_cuda_libraries(directories)
    if loaded:
        os.environ["STETHOS_CUDA_LIBRARIES_LOADED"] = str(loaded)
        logger.info("Preloaded %s CUDA library file(s) for ONNX Runtime", loaded)
    _LOADED = True
    return loaded
