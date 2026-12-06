"""Load the CUDA execution provider and prove its libraries resolve.

The archive check in ``check_cuda_bundle.py`` proves the libraries travel
in the bundle. It does not prove that they are the ones the provider
imports: a bundle can carry a cuBLAS of the wrong major version and every
name would still match. This script asks the loader the harder question.
It preloads the libraries the way the sidecar does, then loads the
provider itself. If a dependency is missing or the wrong version, the
load fails here, on a machine with no GPU, instead of on the machine of
the first clinician with one.

The provider is not initialised and no device is touched, so the check
runs on a build runner. It says "the DLLs resolve", not "the GPU works".

    python scripts/check_cuda_provider.py
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from plugins.base.cuda_runtime import (  # noqa: E402
    cuda_library_directories,
    load_cuda_libraries,
)

__all__ = ["provider_filename", "main"]


def provider_filename(os_name: str = os.name) -> str:
    """The name of the CUDA provider library on a platform."""
    return "onnxruntime_providers_cuda.dll" if os_name == "nt" else "libonnxruntime_providers_cuda.so"


def provider_path() -> Path:
    """The provider library of the installed ONNX Runtime."""
    import onnxruntime.capi as capi

    return Path(capi.__file__).resolve().parent / provider_filename()


def main() -> int:
    directories = cuda_library_directories()
    if not directories:
        print(
            "there is no nvidia directory: this is not a CUDA build",
            file=sys.stderr,
        )
        return 1

    loaded = load_cuda_libraries(directories)
    path = provider_path()
    if not path.exists():
        print(f"the provider is not there: {path}", file=sys.stderr)
        return 1

    try:
        ctypes.CDLL(str(path))
    except OSError as exc:
        print(f"the provider could not be loaded: {exc}", file=sys.stderr)
        return 1

    print(f"the provider loaded with {loaded} library file(s) behind it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
