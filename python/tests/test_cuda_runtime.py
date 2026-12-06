"""The CUDA runtime loader must be safe on every machine.

The sidecar ships the CUDA 12 runtime and cuDNN 9 inside the bundle and
loads them by their full path, because the ONNX Runtime CUDA provider
links against them by name and the dynamic loader does not search the
bundle directory.

The loader has to be a no-op on a machine that has no ``nvidia``
directory - the CPU build has none - and it must never raise: a missing
library is the provider's problem to report, not a crash of the
sidecar.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.cuda_runtime import (  # noqa: E402
    cuda_library_directories,
    ensure_cuda_libraries_loaded,
    load_cuda_libraries,
    nvidia_library_files,
)


def _touch(path: Path, name: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    file = path / name
    file.write_bytes(b"x")
    return file


def test_a_machine_without_the_wheels_has_no_directories(tmp_path):
    assert cuda_library_directories(tmp_path) == []


def test_the_directories_are_found_under_the_nvidia_directory(tmp_path):
    nvidia = tmp_path / "nvidia"
    _touch(nvidia / "cublas" / "lib", "libcublas.so.12")
    _touch(nvidia / "cudnn" / "lib", "libcudnn.so.9")

    directories = cuda_library_directories(tmp_path)

    assert sorted(path.parent.name for path in directories) == ["cublas", "cudnn"]


def test_a_package_is_taken_from_one_directory_only(tmp_path):
    """Two cuDNN installations must not be mixed.

    cuDNN is split into several libraries; a bundle that holds the graph
    library of one version and the heuristic library of another makes the
    provider fail with "cuDNN sublibrary version mismatch".
    """
    first = tmp_path / "first" / "nvidia" / "cudnn" / "lib"
    second = tmp_path / "second" / "nvidia" / "cudnn" / "lib"
    _touch(first, "libcudnn.so.9")
    _touch(second, "libcudnn.so.9")

    # The bundle root is checked first, then the site-packages.
    directories = cuda_library_directories(tmp_path / "first")

    assert [path.parent.parent.parent for path in directories] == [tmp_path / "first"]


def test_a_windows_layout_is_found_under_bin(tmp_path, monkeypatch):
    """The Windows wheels use ``bin`` where the Linux wheels use ``lib``."""
    from plugins.base import cuda_runtime

    monkeypatch.setattr(cuda_runtime, "_IS_WINDOWS", True)
    nvidia = tmp_path / "nvidia"
    _touch(nvidia / "cublas" / "bin", "cublas64_12.dll")
    _touch(nvidia / "cudnn" / "bin", "cudnn64_9.dll")

    directories = cuda_library_directories(tmp_path)

    assert sorted(path.parent.name for path in directories) == ["cublas", "cudnn"]
    assert all(path.name == "bin" for path in directories)


def test_a_windows_lib_folder_without_dlls_does_not_hide_the_bin_folder(
    tmp_path, monkeypatch
):
    """The CUDA runtime wheel on Windows ships ``lib/x64/*.lib`` too.

    ``cudart64_12.dll`` is in ``bin``. Taking the first folder that exists
    puts the DLL nowhere, and the provider then falls back to the CPU on a
    machine with a card.
    """
    from plugins.base import cuda_runtime

    monkeypatch.setattr(cuda_runtime, "_IS_WINDOWS", True)
    package = tmp_path / "nvidia" / "cuda_runtime"
    _touch(package / "lib" / "x64", "cudart.lib")
    dll = _touch(package / "bin", "cudart64_12.dll")

    directories = cuda_library_directories(tmp_path)

    assert directories == [package / "bin"]

    pairs = nvidia_library_files([tmp_path])
    assert pairs == [(dll, Path("nvidia") / "cuda_runtime" / "bin")]


def test_the_windows_loader_loads_every_dll_by_full_path(tmp_path, monkeypatch):
    """A DLL that is loaded by its path satisfies the provider's import.

    ONNX Runtime loads the provider with ``LOAD_WITH_ALTERED_SEARCH_PATH``,
    which does not search the folders of the process, so the DLLs of the
    wheels have to be in the process before the provider asks for them.
    """
    import ctypes

    from plugins.base import cuda_runtime

    cublas = tmp_path / "nvidia" / "cublas" / "bin"
    cublas.mkdir(parents=True)
    (cublas / "cublas64_12.dll").write_bytes(b"MZ")
    (cublas / "cublasLt64_12.dll").write_bytes(b"MZ")

    asked = []

    class FakeCDLL:
        def __init__(self, path, *args, **kwargs):
            asked.append(path)

    monkeypatch.setattr(cuda_runtime, "_IS_WINDOWS", True)
    monkeypatch.setattr(ctypes, "CDLL", FakeCDLL)

    directories = cuda_runtime.cuda_library_directories(tmp_path)
    loaded = cuda_runtime.load_cuda_libraries(directories)

    assert loaded == 2
    assert all(path.endswith(".dll") for path in asked)
    assert {Path(path).name for path in asked} == {"cublas64_12.dll", "cublasLt64_12.dll"}


def test_the_windows_loader_retries_a_dll_whose_dependency_came_later(tmp_path, monkeypatch):
    """``cublas64_12.dll`` imports ``cublasLt64_12.dll``, and sorts first.

    Windows keeps a loaded module in the process, so a second attempt
    after the dependency is in succeeds. The loader does not rely on the
    order the file names happen to have.
    """
    import ctypes

    from plugins.base import cuda_runtime

    folder = tmp_path / "nvidia" / "cublas" / "bin"
    folder.mkdir(parents=True)
    (folder / "cublas64_12.dll").write_bytes(b"MZ")
    (folder / "cublasLt64_12.dll").write_bytes(b"MZ")

    loaded = set()

    class FakeCDLL:
        def __init__(self, path, *args, **kwargs):
            name = Path(path).name
            # The plain cuBLAS library needs cuBLASLt, which the alphabet
            # makes the loader try second.
            if name == "cublas64_12.dll" and "cublasLt64_12.dll" not in loaded:
                raise OSError("cublasLt64_12.dll was not found")
            loaded.add(name)

    monkeypatch.setattr(cuda_runtime, "_IS_WINDOWS", True)
    monkeypatch.setattr(ctypes, "CDLL", FakeCDLL)

    directories = cuda_runtime.cuda_library_directories(tmp_path)

    assert cuda_runtime.load_cuda_libraries(directories) == 2
    assert loaded == {"cublas64_12.dll", "cublasLt64_12.dll"}


def test_the_windows_loader_does_not_need_add_dll_directory(tmp_path, monkeypatch):
    """Python before 3.8 has no ``os.add_dll_directory``; loading still works."""
    import ctypes
    import os

    from plugins.base import cuda_runtime

    folder = tmp_path / "nvidia" / "cublas" / "bin"
    folder.mkdir(parents=True)
    (folder / "cublas64_12.dll").write_bytes(b"MZ")

    monkeypatch.setattr(cuda_runtime, "_IS_WINDOWS", True)
    monkeypatch.delattr(os, "add_dll_directory", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda path, *a, **k: None)

    directories = cuda_runtime.cuda_library_directories(tmp_path)

    assert cuda_runtime.load_cuda_libraries(directories) == 1


def test_a_broken_library_is_not_fatal(tmp_path):
    library = tmp_path / "libcudart.so.12"
    library.write_bytes(b"this is not an ELF file")

    assert load_cuda_libraries([tmp_path]) == 0


def test_loading_without_the_wheels_does_nothing(tmp_path):
    assert ensure_cuda_libraries_loaded(tmp_path) == 0


def test_loading_is_idempotent(tmp_path):
    """The libraries are loaded once, not on every session."""
    nvidia = tmp_path / "nvidia"
    (nvidia / "cuda_runtime" / "lib").mkdir(parents=True)

    first = ensure_cuda_libraries_loaded(tmp_path)
    second = ensure_cuda_libraries_loaded(tmp_path)

    assert first >= 0
    assert second == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
