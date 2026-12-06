"""The provider check names the library of each platform.

The check itself runs in the CUDA build of the release: it loads the
provider against the libraries the sidecar preloads, on a machine with no
GPU. It proves that the imports resolve, which is the half of "the GPU
works" that a build runner can prove.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python" / "scripts"))

from check_cuda_provider import provider_filename  # noqa: E402


def test_the_linux_provider_is_a_shared_object():
    assert provider_filename("posix") == "libonnxruntime_providers_cuda.so"


def test_the_windows_provider_is_a_dll():
    assert provider_filename("nt") == "onnxruntime_providers_cuda.dll"
