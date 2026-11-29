"""The sidecar must not import the torch runtime.

Every shipped model runs through ONNX Runtime. The torch wheel is ~1 GB
on the CPU and ~2.5 GB with CUDA, and it used to be in every installer
for the sake of five small networks that had been converted to ONNX.

This test is the guard: it starts the sidecar in a fresh interpreter
and checks that torch never enters ``sys.modules``. A test in the same
process would not prove anything - another test may have imported torch
already.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"

#: The modules the sidecar imports at startup. If one of them reaches
#: for torch, the guard below fails.
SIDECAR_ENTRY_POINTS = [
    "api.main",
]


def _import_in_a_fresh_interpreter(module: str) -> str:
    """Import a module in a new interpreter and report the loaded modules."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(PYTHON_ROOT)!r})\n"
        f"import {module}\n"
        "print('LOADED:' + ','.join(sorted(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(PYTHON_ROOT),
    )
    if result.returncode != 0:
        pytest.fail(f"importing {module} failed:\n{result.stdout}\n{result.stderr}")
    for line in result.stdout.splitlines():
        if line.startswith("LOADED:"):
            return line[len("LOADED:") :]
    pytest.fail(f"the interpreter did not report its modules:\n{result.stdout}")


@pytest.mark.parametrize("module", SIDECAR_ENTRY_POINTS)
def test_the_sidecar_does_not_import_torch(module: str):
    loaded = _import_in_a_fresh_interpreter(module).split(",")
    forbidden = [name for name in loaded if name == "torch" or name.startswith("torch.")]
    assert not forbidden, (
        f"importing {module} pulled the torch runtime into the sidecar: "
        f"{sorted(forbidden)[:10]}"
    )


def test_the_legacy_models_are_onnx():
    """The five legacy models have to be ONNX graphs with a sidecar."""
    model_dir = PYTHON_ROOT / "models"
    for name in (
        "breath_v1",
        "cxr_classifier_v1",
        "cxr_segmenter_v1",
        "spirometry_v1",
        "fusion_v1",
    ):
        onnx = model_dir / f"{name}.onnx"
        sidecar = model_dir / f"{name}.json"
        assert onnx.exists(), f"{onnx.name} is missing"
        assert sidecar.exists(), f"{sidecar.name} is missing"
        assert onnx.stat().st_size > 0


def test_no_pytorch_checkpoint_is_shipped():
    """The installer ships ``python/models``; it must not carry a .pt file.

    The checkpoints the legacy models were converted from live in
    ``python/models_legacy`` and stay out of the installer.
    """
    model_dir = PYTHON_ROOT / "models"
    checkpoints = sorted(model_dir.glob("*.pt"))
    assert not checkpoints, (
        "the shipped model directory still holds PyTorch checkpoints: "
        f"{[p.name for p in checkpoints]}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
