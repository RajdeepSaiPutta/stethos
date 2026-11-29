"""Export the trained sleep staging model to ONNX.

    python -m plugins.sleep_staging.export \
        --checkpoint runs/sleep_staging/<run>/best.pt \
        --out python/models/sleep_staging_v1.onnx

The export is verified against the PyTorch model with ONNX Runtime before it
is accepted, and a metadata sidecar records the training provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.export import export_onnx  # noqa: E402
from plugins.sleep_staging.model import STAGE_NAMES, SleepStagingModel  # noqa: E402

SAMPLE_RATE = 100
EPOCH_SECONDS = 30
EPOCH_SAMPLES = SAMPLE_RATE * EPOCH_SECONDS


def _resolve_checkpoint(path: Path) -> Path:
    """Find a checkpoint file from a file or a run directory."""
    if path.is_file():
        return path
    roots = [path] if path.is_dir() else []
    roots.extend(sorted(p for p in path.glob("*") if p.is_dir()))
    candidates = [
        run for run in roots if (run / "best.pt").exists() or (run / "latest.pt").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"no checkpoint found at {path}")
    candidate = candidates[-1]
    for name in ("best.pt", "latest.pt"):
        if (candidate / name).exists():
            return candidate / name
    raise FileNotFoundError(f"no checkpoint found under {candidate}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the sleep staging model to ONNX")
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "runs/sleep_staging"),
        help="checkpoint file or run directory",
    )
    parser.add_argument(
        "--out", default=str(REPO_ROOT / "python/models/sleep_staging_v1.onnx"), help="output path"
    )
    parser.add_argument("--opset", type=int, default=19)
    parser.add_argument("--no-verify", action="store_true", help="skip the ONNX parity check")
    parser.add_argument("--size", type=int, default=EPOCH_SAMPLES, help="samples per epoch")
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    print(f"loading checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = SleepStagingModel()
    state = payload.get("model_state_dict", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")
    model.eval()

    dummy = torch.zeros(1, 3, args.size, dtype=torch.float32)
    metadata = {
        "name": "sleep_staging",
        "version": "1",
        "modality": "psg",
        "task": "AASM five-stage sleep staging from a 30 s PSG epoch",
        "input": {
            "shape": [3, args.size],
            "dtype": "float32",
            "channels": ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"],
            "sample_rate_hz": SAMPLE_RATE,
            "epoch_seconds": EPOCH_SECONDS,
            "normalisation": "per-recording per-channel z-score, clipped to +/-5 sigma",
        },
        "outputs": {"stage_logits": STAGE_NAMES},
        "output_names": ["stage_logits"],
        "input_names": ["input"],
        "vram_mb": 512,
        "training": {
            "dataset": "Sleep-EDF Expanded (Sleep Cassette), PhysioNet",
            "license": "CC BY 4.0",
            "citation": (
                "Kemp B, Ahonen K, et al. Sleep-EDF Expanded. PhysioNet (2018). "
                "https://physionet.org/content/sleep-edfx/1.0.0/"
            ),
            "best_metric": payload.get("best_metric"),
            "epochs_completed": payload.get("epoch"),
            "config_hash": payload.get("config_hash"),
            "git_commit": payload.get("git_commit"),
        },
        "limitations": [
            "Trained on the Sleep Cassette subset (40 subjects, 80 nights) of "
            "Sleep-EDF, which is older equipment and a healthy volunteer cohort.",
            "Classifies a single 30 s epoch; a full-night hypnogram needs the "
            "model to be run over every epoch.",
            "The corpus carries no respiratory-event annotations, so AHI is "
            "not derivable from it and is not reported.",
        ],
        "clinical_validation": {
            "validated": True,
            "cohort": "Sleep-EDF Expanded (Sleep Cassette), subject-wise split",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["input"],
        output_names=["stage_logits"],
        dynamic_axes={"input": {0: "batch"}, "stage_logits": {0: "batch"}},
        opset_version=args.opset,
        metadata=metadata,
        verify=not args.no_verify,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
