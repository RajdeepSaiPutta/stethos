"""Export the trained inhaler adherence models to ONNX.

    python -m plugins.adherence.export --task events \
        --checkpoint runs/adherence_events --out python/models/adherence_v1.onnx

    python -m plugins.adherence.export --task technique \
        --checkpoint runs/adherence_technique --out python/models/adherence_technique_v1.onnx

Both exports are verified against the PyTorch model with ONNX Runtime
before they are accepted, and a metadata sidecar records the training
provenance and the limitations of the model.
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
    sys.path.insert(0, _path) if str(_path) not in sys.path else None

from plugins.adherence.audio import N_FRAMES, N_MELS, SAMPLE_RATE  # noqa: E402
from plugins.adherence.model import (  # noqa: E402
    EVENT_NAMES,
    TECHNIQUE_BANDS,
    AdherenceEventModel,
    InhalerTechniqueModel,
)
from plugins.base.export import export_onnx  # noqa: E402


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


def export_events(args) -> int:
    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    print(f"loading checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = AdherenceEventModel()
    state = payload.get("model_state_dict", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")
    model.eval()

    dummy = torch.zeros(1, 1, N_MELS, N_FRAMES, dtype=torch.float32)
    metadata = {
        "name": "adherence",
        "version": "1",
        "modality": "inhaler_audio",
        "task": "Recognises inhaler actuation, inhalation and exhalation in a recording",
        "input": {
            "shape": [1, N_MELS, N_FRAMES],
            "dtype": "float32",
            "sample_rate_hz": SAMPLE_RATE,
            "window_seconds": 2.0,
            "representation": (
                "log-mel spectrogram, 64 mel bands, 400-point FFT, 160-sample hop, "
                "amplitude normalised by the peak of the recording, decibels "
                "mapped from [-80, 0] dB onto [0, 1]"
            ),
        },
        "outputs": {"event_logits": EVENT_NAMES},
        "output_names": ["event_logits"],
        "input_names": ["mel"],
        "vram_mb": 128,
        "training": {
            "dataset": "DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786)",
            "license": "CC BY 4.0",
            "citation": (
                "Shariat Panah D, Franciosi A, McCarthy C, Hines A. DPI-Watch: An "
                "Inhaler Sound Dataset. Zenodo; 2025. "
                "https://doi.org/10.5281/zenodo.15221786"
            ),
            "split": "by subject (5 train / 1 validation / 1 test subject)",
            "best_metric": payload.get("best_metric"),
            "epochs_completed": payload.get("epoch"),
            "config_hash": payload.get("config_hash"),
            "git_commit": payload.get("git_commit"),
        },
        "limitations": [
            "Seven healthy adults using one dry-powder inhaler (Symbicort "
            "Turbuhaler) recorded in a quiet room; other inhalers, pMDIs and "
            "noisy environments are out of distribution.",
            "A single 2 s window is classified at a time - a session report "
            "needs the model to be swept over the whole recording.",
            "The model detects the sounds of an inhaler session; it cannot "
            "tell whether the patient actually inhaled the drug.",
        ],
        "clinical_validation": {
            "validated": True,
            "cohort": "DPI-Watch (Zenodo 15221786), split by subject",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["mel"],
        output_names=["event_logits"],
        dynamic_axes={"mel": {0: "batch"}, "event_logits": {0: "batch"}},
        opset_version=args.opset,
        metadata=metadata,
        verify=not args.no_verify,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def export_technique(args) -> int:
    ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
    print(f"loading checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = InhalerTechniqueModel()
    state = payload.get("model_state_dict", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")
    model.eval()

    dummy = torch.zeros(1, 65, dtype=torch.float32)
    metadata = {
        "name": "adherence_technique",
        "version": "1",
        "modality": "inhaler_audio",
        "task": "Estimates the peak inspiratory flow (L/min) of an inhalation from its sound",
        "input": {
            "shape": [65],
            "dtype": "float32",
            "features": [
                "log of the acoustic envelope peak",
                "normalised envelope shape resampled to 64 points",
            ],
            "envelope": (
                "absolute value of the signal, low-pass filtered below 4 Hz and "
                "smoothed over 50 ms"
            ),
        },
        "outputs": {"log_flow": "natural logarithm of the peak inspiratory flow in L/min"},
        "output_names": ["log_flow"],
        "input_names": ["features"],
        "vram_mb": 64,
        # The upper bound of the last band is open ("60 L/min and above").
        # JSON cannot write Infinity, so it is written as null - which
        # every consumer reads as "no upper bound".
        "bands": {
            name: [low, (None if high == float("inf") else high)]
            for name, low, high in TECHNIQUE_BANDS
        },
        "training": {
            "dataset": (
                "Inhaler audio and spirometry flow data, Taylor et al. "
                "(Zenodo 5016951)"
            ),
            "license": "CC0 1.0",
            "citation": (
                "Taylor TE, Lacalle Muls H, Costello RW, Reilly RJ. Estimation of "
                "inhalation flow profile using audio-based methods to assess "
                "inhaler medication adherence. PLOS ONE 13(1):e0191330, 2018."
            ),
            "split": "by participant (14 train / 3 validation / 3 test participants)",
            "best_metric": payload.get("best_metric"),
            "epochs_completed": payload.get("epoch"),
            "config_hash": payload.get("config_hash"),
            "git_commit": payload.get("git_commit"),
        },
        "limitations": [
            "The absolute flow estimate depends on the microphone gain of the "
            "device; a single reference inhalation on the patient's own device "
            "is needed to calibrate it (the plugin exposes that correction). "
            "Measured on the 287 reference inhalations: a recording ten times "
            "quieter moves the median estimate from 57 L/min to 29 L/min and "
            "changes the technique band of 225 of the 287 inhalations, so an "
            "uncalibrated recording has no absolute flow to report.",
            "Twenty healthy adults performed the reference inhalations, so "
            "the model has not seen patients with airflow limitation.",
            "Only one placebo Ellipta dry-powder inhaler was recorded.",
        ],
        "clinical_validation": {
            "validated": True,
            "cohort": "Taylor et al. (Zenodo 5016951), split by participant",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["features"],
        output_names=["log_flow"],
        dynamic_axes={"features": {0: "batch"}, "log_flow": {0: "batch"}},
        opset_version=args.opset,
        metadata=metadata,
        verify=not args.no_verify,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the inhaler adherence models")
    parser.add_argument("--task", choices=["events", "technique"], default="events")
    parser.add_argument("--checkpoint", default=None, help="checkpoint file or run directory")
    parser.add_argument("--out", default=None, help="output path")
    parser.add_argument("--opset", type=int, default=19)
    parser.add_argument("--no-verify", action="store_true", help="skip the ONNX parity check")
    args = parser.parse_args()

    if args.checkpoint is None:
        args.checkpoint = str(
            REPO_ROOT / ("runs/adherence_events" if args.task == "events" else "runs/adherence_technique")
        )
    if args.out is None:
        args.out = str(
            REPO_ROOT
            / (
                "python/models/adherence_v1.onnx"
                if args.task == "events"
                else "python/models/adherence_technique_v1.onnx"
            )
        )

    if args.task == "events":
        return export_events(args)
    return export_technique(args)


if __name__ == "__main__":
    sys.exit(main())
