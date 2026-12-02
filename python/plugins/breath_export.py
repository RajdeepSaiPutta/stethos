"""Export the SPRSound breath classifier to ONNX.

    python -m plugins.breath_export
    python -m plugins.breath_export --checkpoint ... --out ...

The shipped breath model used to be the legacy one: a CNN trained on
10 000 waveforms generated in-house. This exporter ships the model that
was trained on the **SPRSound** corpus of real respiratory recordings
(3 554 recordings from 385 patients, CC BY 4.0), with a split made by
patient so that no patient is in both halves.

The sidecar runs the ONNX graph; it never imports torch. The export is
verified against the PyTorch model before it is accepted, and the
metadata sidecar says plainly what the model is and is not good for.

**The front end is the contract.** The model is trained on the
spectrogram ``plugins.breath_audio.log_mel_spectrogram`` produces - the
dynamic range mapped onto ``[0, 1]`` - and the sidecar feeds it exactly
that. The legacy model broke this contract: it was trained on raw
decibels and served normalised values, and it answered with a flat
distribution for every recording. ``tests/test_breath_audio.py`` holds
the two ends together.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.export import export_onnx  # noqa: E402
from plugins.breath_audio import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)
from plugins.breath_model import CLASS_NAMES, NUM_CLASSES, BreathCNN  # noqa: E402

DEFAULT_MODEL_DIR = PYTHON_ROOT / "models"
#: The checkpoints live outside ``python/models`` on purpose: that
#: directory is what the installer ships, and the sidecar runs the ONNX
#: graphs, not the checkpoints.
DEFAULT_CHECKPOINT = PYTHON_ROOT / "training_runs" / "breath_sprsound" / "breath_cnn_best.pt"
DEFAULT_OUTPUT = DEFAULT_MODEL_DIR / "breath_v1.onnx"

#: Where the corpus came from, and what its licence is.
CORPUS = "SPRSound (IEEE BioCAS Respiratory Sound Track Challenge)"
CORPUS_URL = "https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound"
CORPUS_LICENSE = "CC BY 4.0"
CORPUS_CITATION = (
    "Q. Zhang, et al. “SPRSound: Open-Source SJTU Paediatric Respiratory Sound "
    "Database”, IEEE Transactions on Biomedical Circuits and Systems (TBioCAS), "
    "vol. 16, no. 5, pp. 867-881, Oct, 2022."
)


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload:
        raise ValueError(f"{path} is not a breath checkpoint")
    return payload


def _report(result) -> None:
    print(
        json.dumps(
            {
                "onnx_path": str(result.onnx_path),
                "metadata_path": str(result.metadata_path) if result.metadata_path else None,
                "max_abs_diff": result.max_abs_diff,
                "verified": result.verified,
                "outputs": list(result.outputs),
                "inputs": list(result.inputs),
            },
            indent=2,
        )
    )


def export(args) -> int:
    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINT)
    if not checkpoint.exists():
        raise SystemExit(
            f"no checkpoint at {checkpoint} - train the model first:\n"
            "  python train_breath.py --data-dir ../data/prepared/sprsound \\\n"
            "      --output-dir python/training_runs/breath_sprsound --epochs 80 \\\n"
            "      --batch-size 64 --balance-classes --select-on macro_f1 \\\n"
            "      --device cuda --seed 20261201"
        )

    payload = _load_checkpoint(checkpoint)
    model = BreathCNN(num_classes=NUM_CLASSES)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    # The time axis is dynamic: a recording of any length gives a
    # spectrogram of any number of frames. The channel axis is the one
    # the classifier expects - [batch, 1, mel, frames].
    dummy = torch.zeros(1, 1, N_MELS, 129, dtype=torch.float32)

    metrics = payload.get("metrics") or {}
    report = metrics.get("report") or {}
    macro_f1 = report.get("macro avg", {}).get("f1-score")
    per_class = {
        name: {
            "precision": report.get(name, {}).get("precision"),
            "recall": report.get(name, {}).get("recall"),
            "f1_score": report.get(name, {}).get("f1-score"),
            "support": report.get(name, {}).get("support"),
        }
        for name in CLASS_NAMES
    }

    metadata: Dict[str, Any] = {
        "name": "breath",
        "version": "1",
        "modality": "breath_audio",
        "task": (
            "Classifies a lung-sound recording as normal, crackle, wheeze or "
            "both"
        ),
        "input": {
            "shape": [1, 1, N_MELS, "frames"],
            "dtype": "float32",
            "sample_rate_hz": SAMPLE_RATE,
            "representation": (
                f"log-mel spectrogram, {N_MELS} mel bands, {N_FFT}-point FFT, "
                f"{HOP_LENGTH}-sample hop, decibel range [-80, 0] mapped onto "
                "[0, 1]"
            ),
        },
        "outputs": {"logits": list(CLASS_NAMES)},
        "output_names": ["logits"],
        "input_names": ["mel"],
        "vram_mb": 64,
        "classes": list(CLASS_NAMES),
        "training": {
            "dataset": CORPUS,
            "dataset_url": CORPUS_URL,
            "license": CORPUS_LICENSE,
            "citation": CORPUS_CITATION,
            "population": (
                "paediatric: 12 007 of the 12 016 windows come from patients "
                "under 18 years old and the median age is 4.0 years"
            ),
            "recording": (
                "Yunting model II stethoscope at the paediatric respiratory "
                "department of Shanghai Children's Medical Center"
            ),
            "split": (
                "by patient: 298 patients (9 372 windows) for training, 75 "
                "patients (2 644 windows) for validation. No recording of a "
                "validation patient is in the training set."
            ),
            "seed": 20261201,
            "epochs_completed": payload.get("epoch"),
            "selected_on": "macro F1 on the validation patients",
            "best_val_f1": macro_f1,
            "val_accuracy": metrics.get("acc"),
            "metrics": {
                "loss": metrics.get("loss"),
                "accuracy": metrics.get("acc"),
                "macro_f1": macro_f1,
                "weighted_f1": report.get("weighted avg", {}).get("f1-score"),
                "per_class": per_class,
            },
            "front_end": (
                "plugins.breath_audio.log_mel_spectrogram - the same function "
                "the sidecar calls"
            ),
        },
        "limitations": [
            "**The corpus is paediatric and this workstation is used on "
            "adults.** SPRSound is the first open-access respiratory sound "
            "database in children: 12 007 of its 12 016 windows come from "
            "patients under 18 and the median age is 4 years. The chest of a "
            "four-year-old does not sound like the chest of a sixty-year-old, "
            "and the model has almost never heard an adult. Its performance on "
            "adults is unknown, and unknown is not good enough to report.",
            "**The \"both\" class is not learnable at this sample size.** "
            "SPRSound holds 36 windows in which a crackle and a wheeze "
            "overlap - 25 of them in the training set and 11 in the "
            "validation set. The classifier does not recognise that class; "
            "its F1 is 0.00, and a recording that holds both sounds is "
            "reported as one of them.",
            "**The performance is not a clinical result.** These are the "
            "numbers on held-out patients of one public corpus, measured "
            "with the labels of that corpus. They are not the sensitivity "
            "and specificity of auscultation by a clinician, and they say "
            "nothing about any other population, device or recording "
            "condition.",
            "**The corpus is small and unevenly distributed.** 78 % of the "
            "windows are normal. The accuracy is therefore high while the "
            "macro F1 is "
            + (f"{macro_f1:.2f}" if isinstance(macro_f1, float) else "much lower")
            + "; the macro F1 is the number to read.",
            "**The model was trained on 1.28-second windows** and is served "
            "whole recordings. The network pools over time, so a long "
            "recording is answered, but the statistics of a long recording "
            "are not those of the window the model was trained on.",
            "**The recordings were made with a Yunting model II "
            "stethoscope**, not with the microphone of this workstation and "
            "not with a handheld stethoscope. The front end normalises the "
            "dynamic range per clip, so a recording made with the microphone "
            "far from the chest is not the same input as one made close to "
            "it.",
            "Rhonchi and stridor were not used: a rhonchus is not a wheeze, "
            "and a stridor is a sound of the upper airway. They are counted "
            "in the preparation report rather than folded into a class.",
        ],
        "clinical_validation": {
            "validated": False,
            "reason": (
                "The model was trained on a public research corpus of "
                "paediatric respiratory sounds and evaluated on held-out "
                "patients of that corpus. No clinical study, no comparison "
                "against auscultation by a clinician and no prospective "
                "validation was carried out, and the corpus is paediatric "
                "while this workstation is used on adults."
            ),
        },
        "provenance": {
            "checkpoint": str(checkpoint),
            "note": (
                "Exported from the PyTorch checkpoint without retraining. "
                "The front end of the training pipeline and the front end of "
                "the sidecar are the same function."
            ),
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["mel"],
        output_names=["logits"],
        dynamic_axes={"mel": {0: "batch", 3: "time"}, "logits": {0: "batch"}},
        metadata=metadata,
    )
    _report(result)
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        help="the .pt checkpoint to export (default: the SPRSound checkpoint)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT),
        help="the output .onnx file",
    )
    args = parser.parse_args(argv)
    return export(args)


if __name__ == "__main__":
    sys.exit(main())
