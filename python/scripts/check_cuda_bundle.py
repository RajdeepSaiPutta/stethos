"""Check that the CUDA libraries travel with the sidecar bundle.

A CUDA build of the sidecar is only a CUDA build if the CUDA runtime, cuBLAS
and cuDNN are inside the bundle. The provider loads them by name, and a name
that is not there does not fail loudly: ONNX Runtime falls back to the CPU,
and the app reports ``device: cpu`` on a machine with a GPU. That is the
worst kind of failure, because the build looks fine and the installer is
twice the size for nothing.

This script reads the archive of the frozen sidecar and asserts that every
library the provider needs is in it. It runs in the build, after PyInstaller
and before the installer is packaged, so a CUDA build that lost cuBLAS stops
the release instead of shipping as a slow CPU build.

    python scripts/check_cuda_bundle.py dist/stethos-sidecar
    python scripts/check_cuda_bundle.py dist/stethos-sidecar.exe
    python scripts/check_cuda_bundle.py dist/stethos-sidecar/     # onedir

The exit code is 0 when every library is there, and 1 with the missing
names when one is not.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

__all__ = ["required_libraries", "archive_names", "missing_libraries"]

#: The libraries the CUDA provider links by name, per platform. The names
#: are prefixes: the wheel ships ``libcublas.so.12.9.2.10`` and Windows
#: ships ``cublas64_12.dll``, and both satisfy the entry the provider
#: declares.
#:
#: The list is read from the provider binary and not guessed: on Linux
#: ``readelf -d libonnxruntime_providers_cuda.so`` names cublas, cublasLt,
#: curand, cufft, cudart and cudnn; on Windows the import table of
#: ``onnxruntime_providers_cuda.dll`` names cublas, cublasLt, cudart,
#: cudnn and cufft. The two cuDNN engine libraries are added because cuDNN
#: loads them itself, by name, the first time a convolution runs.
_POSIX = (
    "libcudart.so.12",
    "libcublas.so.12",
    "libcublasLt.so.12",
    "libcurand.so.10",
    "libcufft.so.11",
    "libcudnn.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
)

_WINDOWS = (
    "cudart64_12.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cufft64_11.dll",
)


def required_libraries(windows: bool) -> tuple:
    """The names a CUDA build of the sidecar has to carry."""
    return _WINDOWS if windows else _POSIX


def archive_names(binary: Path) -> List[str]:
    """The file names inside a frozen sidecar, one level deep.

    A onefile build is an archive, and PyInstaller's own viewer lists what
    is in it. A onedir build is a directory, and the names are read from
    the tree.
    """
    binary = Path(binary)
    if binary.is_dir():
        return sorted(str(path.relative_to(binary)) for path in binary.rglob("*") if path.is_file())

    listing = subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller.utils.cliutils.archive_viewer",
            "-l",
            "-b",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in listing.stdout.splitlines() if line.strip()]


def _basename(name: str) -> str:
    """The file name of an archive entry, with either separator.

    A Windows build may store the destination with backslashes, and a
    Linux build with forward slashes; both name a file that lives in the
    ``nvidia`` directory of the bundle.
    """
    return name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def missing_libraries(names: Iterable[str], windows: bool) -> List[str]:
    """The required libraries that no name in ``names`` satisfies."""
    basenames = [_basename(name) for name in names]
    missing = []
    for required in required_libraries(windows):
        if not any(base.startswith(required) for base in basenames):
            missing.append(required)
    return missing


def main(argv: List[str]) -> int:
    if len(argv) != 2:
        print("usage: check_cuda_bundle.py <sidecar binary or directory>", file=sys.stderr)
        return 2

    binary = Path(argv[1])
    if not binary.exists():
        print(f"the sidecar is not there: {binary}", file=sys.stderr)
        return 2

    windows = binary.suffix.lower() == ".exe"
    names = archive_names(binary)
    missing = missing_libraries(names, windows)

    found = [
        _basename(name)
        for name in names
        if any(_basename(name).startswith(req) for req in required_libraries(windows))
    ]
    print(f"the bundle carries {len(found)} CUDA library file(s)")
    for name in sorted(set(found)):
        print(f"  {name}")

    if missing:
        print()
        print("the bundle is missing the CUDA libraries the provider links:")
        for name in missing:
            print(f"  {name}")
        print()
        print("the provider would fall back to the CPU on a machine with a GPU.")
        return 1

    print("every CUDA library the provider links is in the bundle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
