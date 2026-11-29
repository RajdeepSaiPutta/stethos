"""Generate MODEL_CARDS.md from the model metadata sidecars.

    python scripts/generate_model_cards.py

The cards of the ONNX models are generated from their metadata sidecar, so
they can never drift away from the shipped weights: the dataset, the licence,
the validation numbers and the limitations are the ones the exporter wrote
next to the model.

The five PyTorch models that predate this work carry no sidecar. Their card
is written down here, including the fact that they were trained on synthetic
data — a model card that hides that would be worse than no card at all.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "python" / "models"
OUT_PATH = REPO_ROOT / "MODEL_CARDS.md"


#: The models without a metadata sidecar. The facts are the ones recorded in
#: IMPLEMENTATION_PLAN.md and in the model registry of the sidecar.
LEGACY_CARDS: List[Dict[str, Any]] = [
    {
        "key": "spirometry",
        "file": "spirometry.pt",
        "task": "Flow-volume data → obstruction pattern and GOLD stage",
        "dataset": "synthetic PFT traces (50 000 generated curves)",
        "license": "n/a — generated in-house",
        "split": "synthetic train/validation split",
        "metrics": "no clinical validation; the shipped checkpoint is a "
        "demonstration of the pipeline",
        "limitations": [
            "Trained on **synthetic** spirometry curves, not on measured patient data. "
            "The pattern labels of a real test are not validated by this model.",
            "The GOLD stage is derived from the predicted FEV1/FVC ratio with "
            "reference values, so an error in the prediction becomes an error in "
            "the stage.",
            "Use it to exercise the workstation; do not use it to stage a patient "
            "until it has been retrained on measured PFT data.",
        ],
    },
    {
        "key": "cxr_pathology",
        "file": "cxr_classifier.pt",
        "task": "Chest radiograph → 14 pathology classes",
        "dataset": "synthetic radiographs (5 000 generated images)",
        "license": "n/a — generated in-house",
        "split": "synthetic train/validation split",
        "metrics": "no clinical validation; the shipped checkpoint is a "
        "demonstration of the pipeline",
        "limitations": [
            "Trained on **synthetic** radiographs. The pathology labels are the "
            "labels the generator drew, not the findings of a radiologist.",
            "The per-class AUROC of the synthetic validation set says nothing "
            "about the performance on a real chest X-ray.",
            "Use it to exercise the workstation; do not report its findings.",
        ],
    },
    {
        "key": "cxr_segmentation",
        "file": "cxr_segmenter.pt",
        "task": "Chest radiograph → 12 anatomical segmentation maps",
        "dataset": "synthetic radiographs with generated masks",
        "license": "n/a — generated in-house",
        "split": "synthetic train/validation split",
        "metrics": "no clinical validation; the shipped checkpoint is a "
        "demonstration of the pipeline",
        "limitations": [
            "Trained on **synthetic** radiographs and synthetic masks.",
            "The overlay is a visualisation of the synthetic training signal, "
            "not an anatomical delineation of a real chest X-ray.",
        ],
    },
    {
        "key": "breath_sounds",
        "file": "breath_cnn.pt",
        "task": "Lung sound recording → 12 classes (normal, crackle, wheeze, …)",
        "dataset": "synthetic lung sounds (10 000 generated waveforms)",
        "license": "n/a — generated in-house",
        "split": "synthetic train/validation split",
        "metrics": "no clinical validation; the shipped checkpoint is a "
        "demonstration of the pipeline",
        "limitations": [
            "Trained on **synthetic** lung sounds. The classes are the ones the "
            "generator produced, not auscultation findings of a patient.",
            "The model cannot distinguish a real crackle from a synthetic one "
            "that looks like it.",
            "Use it to exercise the workstation; do not report its findings.",
        ],
    },
    {
        "key": "fusion",
        "file": "fusion.pt",
        "task": "Breath + X-ray + spirometry → one risk level",
        "dataset": "synthetic combinations of the three synthetic modalities",
        "license": "n/a — generated in-house",
        "split": "synthetic train/validation split",
        "metrics": "no clinical validation; the shipped checkpoint is a "
        "demonstration of the pipeline",
        "limitations": [
            "Trained on **synthetic** modality combinations, so its risk level "
            "is not calibrated for any population.",
            "It only accepts the three modalities it was trained on — breath, "
            "chest X-ray and spirometry. The clinical workstations are outside "
            "of it on purpose.",
        ],
    },
]


def escape(text: Any) -> str:
    return str(text if text is not None else "—").replace("|", "\\|")


def bullets(items: Any) -> List[str]:
    if not items:
        return ["- —"]
    return [f"- {escape(item)}" for item in items]


def onnx_cards() -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    for sidecar in sorted(MODEL_DIR.glob("*.json")):
        if sidecar.name == "metadata.json":
            continue
        try:
            data = json.loads(sidecar.read_text())
        except json.JSONDecodeError:
            continue
        if not data.get("modality"):
            continue
        cards.append(
            {
                "key": sidecar.stem,
                "file": sidecar.with_suffix(".onnx").name,
                "task": data.get("task", "—"),
                "dataset": (data.get("training") or {}).get("dataset", "—"),
                "license": (data.get("training") or {}).get("license", "—"),
                "split": (data.get("training") or {}).get("split", "—"),
                "metrics": data.get("training") or {},
                "limitations": data.get("limitations") or [],
                "citation": (data.get("training") or {}).get("citation", ""),
                "vram_mb": data.get("vram_mb"),
                "onnx": True,
            }
        )
    return cards


def metrics_table(metrics: Dict[str, Any]) -> List[str]:
    """The validation numbers of a card, as a small table."""
    rows = [
        "| measure | value |",
        "| --- | --- |",
    ]
    interesting = [
        ("best_val_f1", "validation macro-F1"),
        ("best_metric", "best validation metric"),
        ("cv_ensemble_cindex", "cross-validated ensemble C-index"),
        ("cv_ensemble_cindex_std", "… its standard deviation"),
        ("cv_deep_surv_cindex", "cross-validated DeepSurv C-index"),
        ("cv_cox_ph_cindex", "cross-validated Cox PH C-index"),
        ("cv_ridge", "selected ridge penalty"),
        ("cv_ensemble_cox_weight", "weight of the Cox model in the ensemble"),
        ("val_lav_percent_mae", "validation LAV % MAE"),
        ("val_gg_percent_mae", "validation GG % MAE"),
        ("val_mean_hu_mae", "validation mean-HU MAE"),
        ("val_tissue_dice", "validation tissue Dice"),
        ("test_macro_f1", "held-out test macro-F1"),
        ("test_accuracy", "held-out test accuracy"),
        ("test_cohen_kappa", "held-out test Cohen's kappa"),
        ("val_mae_lpm", "validation MAE (L/min)"),
        ("val_r2", "validation R²"),
        ("in_sample_cindex", "in-sample C-index"),
        ("epochs_completed", "epochs completed"),
        ("split", "split"),
        ("license", "licence"),
        ("dataset", "training data"),
        ("citation", "citation"),
    ]
    for key, label in interesting:
        if key not in metrics:
            continue
        value = metrics[key]
        if isinstance(value, float):
            value = f"{value:.4f}"
        rows.append(f"| {label} | {escape(value)} |")
    if len(rows) == 2:
        rows.append("| — | — |")
    return rows


def main() -> int:
    cards = onnx_cards() + LEGACY_CARDS
    lines: List[str] = []
    lines.append("# Model cards")
    lines.append("")
    lines.append(
        "Every model Stethos ships, with the data it was trained on, the licence "
        "of that data and the measured performance. The cards of the ONNX models "
        "are generated from their metadata sidecar by "
        "`scripts/generate_model_cards.py` — they cannot drift away from the "
        "shipped weights."
    )
    lines.append("")
    lines.append(f"_Generated on {date.today().isoformat()} from `python/models/`._")
    lines.append("")
    lines.append(
        "> **None of these models is a medical device.** Five of them were trained "
        "on synthetic data and carry no clinical validation at all; the six "
        "in-house models are validated on public cohorts and are documented as "
        "such. The limitations of each model are listed with its card."
    )
    lines.append("")

    lines.append("| model | task | data | clinical validation |")
    lines.append("| --- | --- | --- | --- |")
    for card in cards:
        validated = "yes" if card.get("onnx") else "**no** (synthetic training data)"
        lines.append(
            f"| `{card['key']}` | {escape(card['task'])} | {escape(card['dataset'])} | {validated} |"
        )
    lines.append("")

    for card in cards:
        lines.append(f"## `{card['key']}`")
        lines.append("")
        lines.append(f"**Task.** {card['task']}")
        lines.append("")
        lines.append(f"**File.** `python/models/{card['file']}`")
        lines.append("")
        if card.get("vram_mb"):
            lines.append(f"**Resident VRAM.** {card['vram_mb']} MB")
            lines.append("")
        lines.append("**Training data.**")
        lines.append("")
        lines.append(f"- dataset: {escape(card['dataset'])}")
        lines.append(f"- licence: {escape(card['license'])}")
        lines.append(f"- split: {escape(card['split'])}")
        if card.get("citation"):
            lines.append(f"- citation: {card['citation']}")
        lines.append("")
        lines.append("**Measured performance.**")
        lines.append("")
        lines.extend(metrics_table(card.get("metrics") or {}))
        lines.append("")
        lines.append("**Limitations.**")
        lines.append("")
        lines.extend(bullets(card.get("limitations")))
        lines.append("")

    OUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_PATH} ({len(cards)} model cards)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
