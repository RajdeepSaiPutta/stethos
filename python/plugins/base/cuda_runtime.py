"""Make the CUDA libraries of the ``nvidia-*-cu12`` wheels findable.

The ONNX Runtime CUDA provider is a shared library that links against the
CUDA 12 runtime, cuBLAS and cuDNN 9 by name. The dynamic loader only
searches ``LD_LIBRARY_PATH`` and the system directories on Linux, and the
directories of the process on Windows, and none of them contains the
libraries that the ``nvidia-*-cu12`` wheels install into the ``nvidia``
directory of site-packages::

    site-packages/nvidia/cuda_runtime/lib/libcudart.so.12   (Linux)
    site-packages/nvidia/cuda_runtime/bin/cudart64_12.dll   (Windows)
    site-packages/nvidia/cublas/lib/libcublas.so.12
    site-packages/nvidia/cudnn/lib/libcudnn.so.9
    ...

The wheels use ``lib`` on Linux and ``bin`` on Windows, and the two
platforms need two different fixes:

* **Linux**: the libraries are loaded by their **full path** with
  ``RTLD_GLOBAL``. A library that is already in the process satisfies a
  later ``DT_NEEDED`` entry by its SONAME, so the provider finds them
  without the loader ever searching the library path. Setting
  ``LD_LIBRARY_PATH`` from inside the process would not work - the loader
  reads it once, when the process starts.
* **Windows**: every DLL is loaded by its **full path**, and the folder of
  each one is added to the search path of the process with
  ``os.add_dll_directory``. The handle that call returns is kept for the
  life of the process, because releasing it takes the folder off the path
  again. Loading by full path matters: ONNX Runtime loads the provider with
  ``LOAD_WITH_ALTERED_SEARCH_PATH``, which searches the folder of the
  provider before the folders of the process, and a module that is already
  in the process satisfies a later request by its base name.

Both happen in two places, and this module is the implementation of both:

* In the frozen bundle the libraries are copied next to the application
  and a PyInstaller runtime hook (``runtime_hooks/cuda_libs.py``) calls
  :func:`ensure_cuda_libraries_loaded` before anything imports ONNX
  Runtime.
* In a development checkout the same call happens from the model manager
  right before the first session is created.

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
from typing import Any, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "cuda_library_directories",
    "nvidia_library_files",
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

#: Windows needs a different loader from Linux. It is a constant so that a
#: test can exercise the Windows path on a Linux machine.
_IS_WINDOWS = os.name == "nt"

#: The handles of the Windows DLL directories, kept for the life of the
#: process. Releasing one takes its folder off the search path again.
_WINDOWS_DLL_DIRECTORIES: List[Any] = []


def _library_files(directory: Path) -> List[Path]:
    """The shared libraries of a directory, without the symlinks.

    The wheels use ``*.so*`` on Linux and ``*.dll`` on Windows. A symlink
    is skipped: the wheel ships the real file next to it, and a bundle
    that carries both the link and its target wastes the space of two.
    """
    try:
        if _IS_WINDOWS:
            entries = sorted(directory.glob("*.dll"))
        else:
            entries = sorted(directory.glob("*.so*"))
    except OSError:  # pragma: no cover - unreadable directory
        return []
    return [path for path in entries if not path.is_symlink() and path.is_file()]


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


def _library_folder(package: Path) -> Optional[Path]:
    """The folder of a package that holds the libraries of this platform.

    The wheels use ``lib`` on Linux and ``bin`` on Windows, but a Windows
    wheel can also ship a ``lib`` folder with the import libraries
    (``.lib``) of the compiler, and that folder has no DLL in it. The
    folder is chosen by what is inside it, not by its name.
    """
    folders = ("bin", "lib") if _IS_WINDOWS else ("lib", "bin")
    for folder in folders:
        candidate = package / folder
        if not candidate.is_dir():
            continue
        if _library_files(candidate):
            return candidate
    return None


def cuda_library_directories(root: Optional[Path] = None) -> List[Path]:
    """Every directory that holds the CUDA libraries of the wheels.

    The frozen bundle carries them in ``<bundle>/nvidia/<package>/lib`` on
    Linux and ``<bundle>/nvidia/<package>/bin`` on Windows; a development
    checkout has the same layout inside site-packages.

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
            if package.name in by_package or not package.is_dir():
                continue
            folder = _library_folder(package)
            if folder is not None:
                by_package[package.name] = folder
    return list(by_package.values())


def nvidia_library_files(
    site_dirs: Optional[Iterable[Path]] = None,
) -> List[Tuple[Path, Path]]:
    """Every library the ``nvidia`` wheels hold, and where it belongs.

    The result is a list of ``(source, folder inside the bundle)`` pairs.
    The build asks for it, so that ``sidecar.spec`` and the runtime look
    for the libraries in the same folders: the spec used to take the
    first of ``lib`` and ``bin`` that existed, and on Windows the
    ``lib`` folder of the CUDA runtime wheel holds only ``.lib`` files,
    so ``cudart64_12.dll`` never made it into the bundle.
    """
    roots = list(site_dirs) if site_dirs is not None else _site_packages()
    seen: set[str] = set()
    pairs: List[Tuple[Path, Path]] = []
    for site_dir in roots:
        nvidia = Path(site_dir) / "nvidia"
        if not nvidia.is_dir():
            continue
        for package in sorted(nvidia.iterdir()):
            if package.name in seen or not package.is_dir():
                continue
            folder = _library_folder(package)
            if folder is None:
                continue
            seen.add(package.name)
            for path in _library_files(folder):
                pairs.append((path, Path("nvidia") / package.name / folder.name))
    return pairs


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
    """Make the libraries of the directories usable; return how many there are.

    On Linux every library is loaded by its full path with
    ``RTLD_GLOBAL``, which satisfies the later ``DT_NEEDED`` entries of
    the provider. On Windows the folder of every library is added to the
    search path of the process instead, because Windows resolves a
    dependency by name from the folders of the process.

    A library that cannot be loaded is not fatal: it is either a helper
    the provider does not need, or a dependency that is already in the
    process. The provider falls back to the CPU if it really needs one of
    them.
    """
    if _IS_WINDOWS:
        return _load_windows_libraries(directories)

    loaded = 0
    for directory in _ordered(directories):
        for path in _library_files(directory):
            try:
                ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL)
                loaded += 1
            except Exception:
                continue
    return loaded


def _load_windows_libraries(directories: Iterable[Path]) -> int:
    """Load the CUDA DLLs by full path and put their folders on the path.

    Windows resolves a dependency by name from the folders of the process,
    but the provider is loaded with ``LOAD_WITH_ALTERED_SEARCH_PATH``,
    which searches the folder of the provider itself before the folders of
    the process. Loading every DLL by its full path before the provider is
    loaded is what works in both cases: Windows keeps a loaded module in a
    table keyed by its base name, and a later request for
    ``cublas64_12.dll`` returns that module instead of searching for it.

    The folders are also added to the search path of the process with
    ``os.add_dll_directory``, for a dependency that is loaded lazily after
    this call. The handle of that call is kept for the life of the
    process: releasing it takes the folder off the path again.
    """
    loaded = 0
    pending: List[Path] = []
    for directory in _ordered(directories):
        try:
            _WINDOWS_DLL_DIRECTORIES.append(os.add_dll_directory(str(directory)))
        except (AttributeError, OSError):  # pragma: no cover - old Python
            pass
        pending.extend(_library_files(directory))

    # A DLL can depend on one that sorts after it: ``cublas64_12.dll``
    # imports ``cublasLt64_12.dll``, and the alphabet puts the first one
    # first. A failed load is retried, because the dependency may have
    # been loaded by then. Three passes are enough for the layers of the
    # stack (runtime, cuBLAS, cuDNN), and a cycle would simply stop.
    for _ in range(3):
        failed: List[Path] = []
        for path in pending:
            try:
                ctypes.CDLL(str(path.resolve()))
                loaded += 1
            except Exception:
                failed.append(path)
        if len(failed) == len(pending):
            break
        pending = failed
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
