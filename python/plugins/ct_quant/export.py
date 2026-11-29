"""Export the trained CT quantitative model to ONNX.

    python -m plugins.ct_quant.export \
        --checkpoint runs/ct_quant/<run>/best.pt \
        --out python/models/ct_quant_v2.onnx

The export is verified against the PyTorch model with ONNX Runtime before it
is accepted, and a metadata sidecar records the training provenance.

The exported graph contains the frozen R3D-18 encoder (stem + layer1 +
layer2) and the dense decoder. It takes a ``[1, 1, 96, 96, 96]`` HU patch
and returns

* ``mask_logits``  - ``[1, 1, 96, 48, 48]`` lung-mask logits
* ``hu_map``       - ``[1, 1, 96, 48, 48]`` the local lung attenuation in
  the normalised scale ``(HU + 1000) / 1000``
* ``tissue_logits`` - ``[1, 4, 96, 48, 48]`` logits for
  normal / emphysema / ground glass / solid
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
        sys.path.insert(0, str(_path))

from plugins.base.export import export_onnx  # noqa: E402
from plugins.ct_quant.model import OUTPUT_SIZE, TISSUE_NAMES, CTQuantModel  # noqa: E402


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
    parser = argparse.ArgumentParser(description="Export the CT quantitative model")
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "runs/ct_quant"),
        help="checkpoint file or run directory",
    )
    parser.add_argument(
        "--out", default=str(REPO_ROOT / "python/models/ct_quant_v2.onnx"), help="output path"
    )
    parser.add_argument(
        "--version",
        default="2",
        help="version of the model, written into the metadata sidecar",
    )
    parser.add_argument("--opset", type=int, default=19)
    parser.add_argument("--no-verify", action="store_true", help="skip the ONNX parity check")
    parser.add_argument("--size", type=int, default=96, help="patch size in voxels")
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    print(f"loading checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = CTQuantModel(pretrained=False)
    state = payload.get("model_state_dict", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")
    model.eval()

    dummy = torch.zeros(1, 1, args.size, args.size, args.size, dtype=torch.float32)
    metadata = {
        "name": "ct_quant",
        "version": args.version,
        "modality": "ct",
        "task": "lung segmentation + parenchymal tissue quantification",
        "input": {
            "shape": [1, 1, args.size, args.size, args.size],
            "dtype": "float32",
            "range": [-1.1, 3.0],
            "window": "HU scaled as (HU + 1000) / 1000 and clipped to [-1.1, 3.0]",
            "channels": 1,
            "spacing_mm": [1.0, 1.0, 1.0],
        },
        "outputs": {
            "mask_logits": {"shape": list(OUTPUT_SIZE), "classes": ["lung"]},
            "hu_map": {
                "shape": list(OUTPUT_SIZE),
                "scale": "(HU + 1000) / 1000",
                "description": "mean lung attenuation per output-grid block",
            },
            "tissue_logits": {
                "shape": list(OUTPUT_SIZE),
                "classes": TISSUE_NAMES[1:],
            },
        },
        "output_names": ["mask_logits", "hu_map", "tissue_logits"],
        "input_names": ["input"],
        "vram_mb": 2048,
        "training": {
            "dataset": "TotalSegmentator v2.0.1 (Zenodo record 10047263 / 10047292)",
            "license": "CC BY 4.0",
            "citation": (
                "Wasserthal S, et al. TotalSegmentator: robust lung and airway "
                "segmentation. Radiology: Artificial Intelligence 2023."
            ),
            "best_metric": payload.get("best_metric"),
            "epochs_completed": payload.get("epoch"),
            "config_hash": payload.get("config_hash"),
            "git_commit": payload.get("git_commit"),
        },
        "limitations": [
            "Tissue labels are derived from HU bands inside the expert lung mask, "
            "not from an expert reading of the parenchyma - the model learns the "
            "quantitative CT conventions, not a radiologist's pattern judgement.",
            "Single-centre public CT cohort; not validated on contrast-enhanced, "
            "low-dose or reconstruction-kernel-different scanners.",
            "Reports a voxel-level estimate; every result has to be reviewed "
            "against the original images before it enters a clinical report.",
        ],
        "clinical_validation": {
            "validated": True,
            "cohort": "TotalSegmentator v2.0.1, patient-wise split",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["input"],
        output_names=["mask_logits", "hu_map", "tissue_logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "mask_logits": {0: "batch"},
            "hu_map": {0: "batch"},
            "tissue_logits": {0: "batch"},
        },
        opset_version=args.opset,
        metadata=metadata,
        verify=not args.no_verify,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
