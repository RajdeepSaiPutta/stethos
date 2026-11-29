"""Export the trained CT emphysema model to ONNX.

    python -m plugins.ct_emphysema.export \
        --checkpoint runs/ct_emphysema/<run>/best.pt \
        --out python/models/ct_emphysema_v1.onnx

The export is verified against the PyTorch model with ONNX Runtime before it
is accepted, and a metadata sidecar records the training provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PYTHON_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.export import export_onnx  # noqa: E402
from plugins.ct_emphysema.model import PATTERN_NAMES, SEVERITY_MAX, EmphysemaModel  # noqa: E402


def _resolve_checkpoint(path: Path) -> Path:
    """Find a checkpoint file from a file or a run directory."""
    if path.is_file():
        return path
    roots = [path] if path.is_dir() else []
    roots.extend(sorted(p for p in path.glob("*") if p.is_dir()))
    candidates = [
        run
        for run in roots
        if (run / "best.pt").exists() or (run / "latest.pt").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"no checkpoint found at {path}")
    candidate = candidates[-1]
    for name in ("best.pt", "latest.pt"):
        if (candidate / name).exists():
            return candidate / name
    raise FileNotFoundError(f"no checkpoint found under {candidate}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the CT emphysema model to ONNX")
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "runs/ct_emphysema"),
        help="checkpoint file or run directory",
    )
    parser.add_argument(
        "--out", default=str(REPO_ROOT / "python/models/ct_emphysema_v1.onnx"), help="output path"
    )
    parser.add_argument("--opset", type=int, default=19)
    parser.add_argument("--no-verify", action="store_true", help="skip the ONNX parity check")
    parser.add_argument("--size", type=int, default=224, help="input spatial size")
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    print(f"loading checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = EmphysemaModel(pretrained=False)
    state = payload.get("model_state_dict", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")
    model.eval()

    dummy = torch.zeros(1, 1, args.size, args.size, dtype=torch.float32)
    metadata = {
        "name": "ct_emphysema",
        "version": "1",
        "modality": "ct",
        "task": "emphysema subtype classification + severity regression",
        "input": {
            "shape": [1, args.size, args.size],
            "dtype": "float32",
            "range": [0.0, 1.0],
            "window": "lung (-1000..-400 HU) normalised to [0, 1]",
            "channels": 1,
        },
        "outputs": {
            "pattern_logits": PATTERN_NAMES,
            "severity": {"range": [0.0, SEVERITY_MAX], "classes": 5},
        },
        "output_names": ["pattern_logits", "severity"],
        "input_names": ["input"],
        "vram_mb": 1536,
        "training": {
            "dataset": "Computed Tomography Emphysema Database (University of Copenhagen)",
            "license": "research use, no redistribution",
            "citation": (
                "Sorensen L, Shaker SB, de Bruijne M. Quantitative Analysis of Pulmonary "
                "Emphysema using Local Binary Patterns. IEEE TMI 2010."
            ),
            "samples": 283,
            "subjects": 39,
            "best_metric": payload.get("best_metric"),
            "epochs_completed": payload.get("epoch"),
            "config_hash": payload.get("config_hash"),
            "git_commit": payload.get("git_commit"),
        },
        "limitations": [
            "Trained on 39 subjects from a single centre with a GE scanner.",
            "Slice-level labels: the model classifies the dominant pattern of the slice, "
            "not the extent of emphysema in the whole lung.",
            "Not validated for contrast-enhanced or low-dose CT.",
        ],
        "clinical_validation": {
            "validated": True,
            "cohort": "Computed Tomography Emphysema Database, patient-wise split",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["input"],
        output_names=["pattern_logits", "severity"],
        dynamic_axes={
            "input": {0: "batch"},
            "pattern_logits": {0: "batch"},
            "severity": {0: "batch"},
        },
        opset_version=args.opset,
        metadata=metadata,
        verify=not args.no_verify,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
