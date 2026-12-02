"""Generate MODEL_CARDS.md from the model metadata sidecars.

    python scripts/generate_model_cards.py

The cards are generated from the metadata sidecar of every shipped
model, so they can never drift away from the shipped weights: the
dataset, the licence, the validation numbers and the limitations are the
ones the exporter wrote next to the model.

The three models that predate the in-house work were trained on
synthetic data. They were converted to ONNX without retraining, and
their sidecars say so - a model card that hides that would be worse
than no card at all.

The fusion head is a fourth case: it was **never trained at all**. It
carries the initial weights of its architecture, so it reports no
finding, and the card says that instead of counting it as a model
trained on real data.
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
LEGACY_CARDS: List[Dict[str, Any]] = []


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
        validation = data.get("clinical_validation") or {}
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
                "validated": bool(validation.get("validated", False)),
                "validation_cohort": validation.get("cohort"),
                "validation_reason": validation.get("reason"),
                # A model that reports no finding says so here, so the
                # summary table can count it apart from a model that was
                # trained on real data.
                "produces_finding": data.get("produces_finding", True),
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
        ("volume_validation_scans", "held-out scans validated at full resolution"),
        ("volume_validation_dice_mean", "volume-level lung Dice (mean)"),
        ("volume_validation_dice_median", "volume-level lung Dice (median)"),
        ("volume_validation_dice_min", "volume-level lung Dice (worst)"),
        ("volume_validation_dice_max", "volume-level lung Dice (best)"),
        (
            "volume_validation_volume_error_ml_mean",
            "volume-level lung volume error, mL (mean)",
        ),
        (
            "volume_validation_volume_error_ml_max",
            "volume-level lung volume error, mL (worst)",
        ),
        (
            "volume_validation_false_positive_ml_mean",
            "volume-level false positive, mL (mean)",
        ),
        (
            "volume_validation_false_negative_ml_mean",
            "volume-level false negative, mL (mean)",
        ),
        ("volume_validation_lav_error_mean", "volume-level LAV % error (mean)"),
        ("volume_validation_gg_error_mean", "volume-level GG % error (mean)"),
        ("volume_validation_mean_hu_error_mean", "volume-level mean-HU error (mean)"),
        ("external_validation_cohort", "external validation cohort"),
        ("external_validation_scored", "external volumes scored"),
        ("external_validation_skipped", "external volumes that carry no attenuation"),
        ("external_validation_skipped_reason", "why the other external volumes were skipped"),
        ("external_validation_lung_dice_mean", "external lung Dice (mean)"),
        ("external_validation_lung_dice_median", "external lung Dice (median)"),
        ("external_validation_lung_dice_min", "external lung Dice (worst)"),
        ("external_validation_lung_dice_max", "external lung Dice (best)"),
        (
            "external_validation_lung_volume_error_ml_mean",
            "external lung volume error, mL (mean)",
        ),
        (
            "external_validation_false_positive_ml_mean",
            "external false positive, mL (mean)",
        ),
        (
            "external_validation_false_negative_ml_mean",
            "external false negative, mL (mean)",
        ),
        (
            "external_validation_infection_dice_mean",
            "external dense-parenchyma vs expert infection Dice (mean)",
        ),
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

    # The counts are worked out from the cards, so they cannot drift
    # away from the models that actually ship.
    never_trained = [
        card
        for card in cards
        if card.get("produces_finding") is False
        or "never trained" in str(card.get("dataset", "")).lower()
    ]
    synthetic = [
        card
        for card in cards
        if "synthetic" in str(card.get("dataset", "")).lower()
    ]
    validated = [card for card in cards if card.get("validated")]
    unvalidated = [
        card
        for card in cards
        if card not in synthetic
        and card not in never_trained
        and not card.get("validated")
    ]
    def _plural(count: int, singular: str, plural: str) -> str:
        return f"{count} {singular if count == 1 else plural}"

    lines.append("> **None of these models is a medical device.**")
    lines.append(">")
    lines.append("> | trained on | models | clinical validation |")
    lines.append("> | --- | --- | --- |")
    lines.append(
        f"> | synthetic data | {len(synthetic)} | none at all |"
    )
    lines.append(
        f"> | a public cohort | {len(validated)} | held-out patients of that cohort |"
    )
    lines.append(
        f"> | real data | {len(unvalidated)} | none - the reason is on the card |"
    )
    if never_trained:
        lines.append(
            f"> | never trained | {len(never_trained)} | none - it reports no finding |"
        )
    lines.append(">")
    lines.append(
        "> The limitations of each model are listed with its card, and a model "
        "that does not know a class says so."
    )
    lines.append("")

    lines.append("| model | task | data | clinical validation |")
    lines.append("| --- | --- | --- | --- |")
    for card in cards:
        if card.get("validated"):
            validated_text = "yes"
            cohort = card.get("validation_cohort")
            if cohort:
                validated_text += f" ({escape(cohort)})"
        else:
            reason = card.get("validation_reason") or ""
            if "synthetic" in str(card.get("dataset", "")).lower():
                validated_text = "**no** (synthetic training data)"
            else:
                validated_text = "**no**"
            if reason:
                validated_text += f" — {escape(reason)}"
        lines.append(
            f"| `{card['key']}` | {escape(card['task'])} | {escape(card['dataset'])} | {validated_text} |"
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
        for key, label in (
            ("population", "population"),
            ("recording", "recording"),
        ):
            value = (card.get("metrics") or {}).get(key)
            if value:
                lines.append(f"- {label}: {escape(value)}")
        if card.get("citation"):
            lines.append(f"- citation: {card['citation']}")
        lines.append("")
        lines.append("**Clinical validation.**")
        lines.append("")
        if card.get("validated"):
            lines.append(
                f"- yes — {escape(card.get('validation_cohort') or 'a public cohort')}"
            )
            volume = (card.get("metrics") or {}).get("volume_validation_dice_mean")
            if volume is not None:
                lines.append(
                    f"- at full resolution on {card['metrics'].get('volume_validation_scans', '?')} "
                    f"held-out scans: lung Dice {float(volume):.3f} on average"
                )
            external = (card.get("metrics") or {}).get("external_validation_lung_dice_mean")
            if external is not None:
                metrics = card["metrics"]
                lines.append(
                    f"- externally, on {metrics.get('external_validation_scored', '?')} volumes of "
                    f"{metrics.get('external_validation_cohort', 'another cohort')}: lung Dice "
                    f"{float(external):.3f} on average"
                )
                skipped = metrics.get("external_validation_skipped")
                if skipped:
                    lines.append(
                        f"- {skipped} of the external volumes carry no attenuation and could not "
                        "be scored at all"
                    )
        else:
            lines.append(
                f"- **no** — {escape(card.get('validation_reason') or 'the model was not validated on measured patient data')}"
            )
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
