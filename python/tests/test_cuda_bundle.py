"""The CUDA build of the sidecar has to carry the libraries it links.

The provider loads ``cudart64_12.dll``, ``cublas64_12.dll`` and
``cudnn64_9.dll`` by name on Windows and their ``.so`` equivalents on
Linux. A missing name does not raise: ONNX Runtime falls back to the CPU
and the app reports a CPU device on a machine with a GPU, which is a
failure that looks like a working install. The build asks this module
before it packages the installer.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python" / "scripts"))

from check_cuda_bundle import (  # noqa: E402
    archive_names,
    missing_libraries,
    required_libraries,
)


def test_the_linux_names_are_the_ones_the_provider_links():
    required = required_libraries(windows=False)
    assert "libcudart.so.12" in required
    assert "libcublas.so.12" in required
    assert "libcublasLt.so.12" in required
    assert "libcurand.so.10" in required
    assert "libcudnn.so.9" in required


def test_the_windows_names_are_the_ones_the_provider_links():
    required = required_libraries(windows=True)
    assert "cudart64_12.dll" in required
    assert "cublas64_12.dll" in required
    assert "cublasLt64_12.dll" in required
    assert "cudnn64_9.dll" in required


def test_a_full_linux_bundle_has_nothing_missing():
    names = [
        "nvidia/cuda_runtime/lib/libcudart.so.12.9.79",
        "nvidia/cublas/lib/libcublas.so.12.9.2.10",
        "nvidia/cublas/lib/libcublasLt.so.12.9.2.10",
        "nvidia/curand/lib/libcurand.so.10.3.10",
        "nvidia/cufft/lib/libcufft.so.11.4.1",
        "nvidia/cudnn/lib/libcudnn.so.9.29.0",
        "nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9.29.0",
        "nvidia/cudnn/lib/libcudnn_engines_runtime_compiled.so.9.29.0",
    ]
    assert missing_libraries(names, windows=False) == []


def test_the_windows_layout_is_matched():
    names = [
        "nvidia/cuda_runtime/bin/cudart64_12.dll",
        "nvidia/cublas/bin/cublas64_12.dll",
        "nvidia/cublas/bin/cublasLt64_12.dll",
        "nvidia/cudnn/bin/cudnn64_9.dll",
        "nvidia/cudnn/bin/cudnn_engines_precompiled64_9.dll",
        "nvidia/cudnn/bin/cudnn_engines_runtime_compiled64_9.dll",
        "nvidia/cufft/bin/cufft64_11.dll",
    ]
    assert missing_libraries(names, windows=True) == []


def test_a_windows_archive_may_store_backslashes():
    """PyInstaller on Windows may name the entries with ``\\``."""
    names = [
        "nvidia\\cuda_runtime\\bin\\cudart64_12.dll",
        "nvidia\\cublas\\bin\\cublas64_12.dll",
        "nvidia\\cublas\\bin\\cublasLt64_12.dll",
        "nvidia\\cudnn\\bin\\cudnn64_9.dll",
        "nvidia\\cudnn\\bin\\cudnn_engines_precompiled64_9.dll",
        "nvidia\\cudnn\\bin\\cudnn_engines_runtime_compiled64_9.dll",
        "nvidia\\cufft\\bin\\cufft64_11.dll",
    ]
    assert missing_libraries(names, windows=True) == []


def test_cublas_is_the_one_the_extras_leave_out():
    """The extras of ONNX Runtime do not name cuBLAS.

    It arrives today only as a dependency of the cuDNN wheel, so a bundle
    built without that dependency - or with it filtered out - is missing
    the library the provider links. The requirements ask for it by name.
    """
    names = [
        "nvidia/cuda_runtime/bin/cudart64_12.dll",
        "nvidia/cudnn/bin/cudnn64_9.dll",
        "nvidia/cudnn/bin/cudnn_engines_precompiled64_9.dll",
        "nvidia/cudnn/bin/cudnn_engines_runtime_compiled64_9.dll",
        "nvidia/cufft/bin/cufft64_11.dll",
    ]
    assert missing_libraries(names, windows=True) == [
        "cublas64_12.dll",
        "cublasLt64_12.dll",
    ]


def test_a_cpu_bundle_is_missing_everything():
    missing = missing_libraries(
        ["api/main.py", "onnxruntime/capi/onnxruntime.dll"], windows=True
    )
    assert len(missing) == len(required_libraries(windows=True))


def test_a_directory_bundle_is_read_from_the_tree(tmp_path):
    root = tmp_path / "stethos-sidecar"
    (root / "_internal" / "nvidia" / "cublas" / "lib").mkdir(parents=True)
    (root / "_internal" / "nvidia" / "cublas" / "lib" / "libcublas.so.12.9").write_text("x")

    names = archive_names(root)
    assert any(name.endswith("libcublas.so.12.9") for name in names)
