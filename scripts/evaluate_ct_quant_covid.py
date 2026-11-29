"""External validation of the CT quantitative model on the COVID-19 CT corpus.

The 20 volumes of the COVID-19-CT-Seg benchmark were **never** used for
training: the model saw the TotalSegmentator corpus and nothing else.
The benchmark comes with a hand-drawn lung mask (labels 1 and 2) and an
infection mask (label 3), so it answers two questions at once:

* does the lung segmentation still hold on a completely different
  scanner and a completely different population?
* does the model find the ground-glass opacities of COVID-19 pneumonia?

    python scripts/evaluate_ct_quant_covid.py --model ct_quant_v2
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.ct_quant.plugin import _looks_like_hounsfield  # noqa: E402

logger = logging.getLogger("ct_quant_covid")

COVID_ROOT = REPO_ROOT / "data/raw/covid_ct"
CT_DIR = COVID_ROOT / "COVID-19-CT-Seg_20cases"
MASK_DIR = COVID_ROOT / "Lung_and_Infection_Mask"


def _plugin(model_key: str):
    from plugins.base.model_manager import ModelManager
    from plugins.ct_quant.plugin import CTQuantPlugin

    manager = ModelManager(REPO_ROOT / "python/models")
    return CTQuantPlugin(model_key=model_key, model_manager=manager)


def _input_for(path: Path):
    from plugins.base import InferenceInput

    return InferenceInput(modality="ct_quant", data_path=str(path))


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(a.sum()) + float(b.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / denominator)


def evaluate_case(plugin, case: Path) -> Optional[Dict[str, object]]:
    import nibabel as nib

    mask_path = MASK_DIR / case.name
    if not mask_path.exists():
        return None

    reference = np.asanyarray(nib.load(str(mask_path)).dataobj)
    expert_lung = (reference == 1) | (reference == 2)
    expert_infection = reference == 3
    if not expert_lung.any():
        return None

    # Half of this benchmark is stored as an **8-bit windowed image**: the
    # values run from 0 to 255 and the attenuation is not in the file any
    # more.  A quantitative measurement cannot be made from such a volume,
    # and scoring it would say more about the benchmark than about the
    # model.  The case is therefore skipped, with the reason.
    image = nib.load(str(case))
    raw = np.asanyarray(image.dataobj)
    if not _looks_like_hounsfield(raw):
        return {
            "case": case.name,
            "skipped": True,
            "reason": (
                "the benchmark stores this volume as an 8-bit windowed image "
                f"(values {float(raw.min()):.0f}…{float(raw.max()):.0f}); the "
                "attenuation is not in the file"
            ),
            "success": False,
        }

    started = time.time()
    preprocessed = plugin.preprocess(_input_for(case))
    raw = plugin.infer(preprocessed, {})
    output = plugin.postprocess(raw, {})
    elapsed = time.time() - started

    from plugins.ct_quant.plugin import _resample_isotropic, _upsample

    volume = preprocessed["volume"]
    mask = _upsample(raw.get("mask_clean", raw["mask"]), order=0) > 0.5
    reference_1mm = _resample_isotropic(
        expert_lung.astype(np.float32), preprocessed["spacing"], order=0
    ) > 0.5
    infection_1mm = _resample_isotropic(
        expert_infection.astype(np.float32), preprocessed["spacing"], order=0
    ) > 0.5

    depth = min(mask.shape[0], reference_1mm.shape[0], infection_1mm.shape[0])
    height = min(mask.shape[1], reference_1mm.shape[1], infection_1mm.shape[1])
    width = min(mask.shape[2], reference_1mm.shape[2], infection_1mm.shape[2])
    mask = mask[:depth, :height, :width]
    reference_1mm = reference_1mm[:depth, :height, :width]
    infection_1mm = infection_1mm[:depth, :height, :width]
    hu = volume[:depth, :height, :width]

    # The model's own notion of the diseased parenchyma: everything in the
    # lung that is denser than -700 HU - the ground-glass and the solid
    # class together.
    model_disease = mask & (hu >= -700.0)
    voxel_ml = 0.001

    results = output.results if output.success else {}
    return {
        "case": case.name,
        "seconds": round(elapsed, 1),
        "success": bool(output.success),
        "error": output.error,
        "expert_lung_ml": round(float(reference_1mm.sum()) * voxel_ml, 1),
        "model_lung_ml": round(float(mask.sum()) * voxel_ml, 1),
        "lung_volume_error_ml": round(
            float(mask.sum()) * voxel_ml - float(reference_1mm.sum()) * voxel_ml, 1
        ),
        "lung_dice": round(_dice(mask, reference_1mm), 4),
        "false_positive_ml": round(float((mask & ~reference_1mm).sum()) * voxel_ml, 1),
        "false_negative_ml": round(float((~mask & reference_1mm).sum()) * voxel_ml, 1),
        "expert_infection_ml": round(float(infection_1mm.sum()) * voxel_ml, 1),
        "model_disease_ml": round(float(model_disease.sum()) * voxel_ml, 1),
        "infection_dice": round(_dice(model_disease, infection_1mm), 4),
        "lav_percent": results.get("lav_percent"),
        "gg_percent": results.get("gg_percent"),
        "mean_hu": results.get("mean_hu"),
    }


def aggregate(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """The numbers over the cases that could be scored.

    The cases the benchmark stores as 8-bit windowed images are left out
    - they cannot be measured - and they are counted separately, so the
    report never hides them.
    """
    scored = [row for row in rows if not row.get("skipped")]
    skipped = [row for row in rows if row.get("skipped")]

    def stats(key: str) -> Dict[str, float]:
        values = [
            float(row[key])
            for row in scored
            if row.get(key) is not None and np.isfinite(float(row[key]))
        ]
        if not values:
            return {}
        return {
            "mean": round(float(np.mean(values)), 3),
            "median": round(float(np.median(values)), 3),
            "min": round(float(np.min(values)), 3),
            "max": round(float(np.max(values)), 3),
        }

    return {
        "cases": len(rows),
        "scored": len(scored),
        "skipped": len(skipped),
        "skipped_cases": [row["case"] for row in skipped],
        "failed": sum(1 for row in scored if not row.get("success")),
        "lung_dice": stats("lung_dice"),
        "lung_volume_error_ml": stats("lung_volume_error_ml"),
        "false_positive_ml": stats("false_positive_ml"),
        "false_negative_ml": stats("false_negative_ml"),
        "infection_dice": stats("infection_dice"),
        "expert_infection_ml": stats("expert_infection_ml"),
        "model_disease_ml": stats("model_disease_ml"),
        "lav_percent": stats("lav_percent"),
        "gg_percent": stats("gg_percent"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ct_quant_v2")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "runs/ct_quant/covid_validation.json"),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plugin = _plugin(args.model)

    cases = sorted(CT_DIR.glob("*.nii.gz"))
    if args.limit:
        cases = cases[: args.limit]

    rows: List[Dict[str, object]] = []
    for number, case in enumerate(cases, start=1):
        row = evaluate_case(plugin, case)
        if row is None:
            continue
        rows.append(row)
        if row.get("skipped"):
            logger.info("%d/%d %s: skipped - %s", number, len(cases), case.name, row["reason"])
            continue
        logger.info(
            "%d/%d %s: lung dice %.3f | %0.0f ml vs %0.0f ml | infection %.0f ml vs %.0f ml",
            number,
            len(cases),
            case.name,
            row["lung_dice"],
            row["model_lung_ml"],
            row["expert_lung_ml"],
            row["model_disease_ml"],
            row["expert_infection_ml"],
        )

    summary = aggregate(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "rows": rows, "summary": summary}, indent=2))
    logger.info("summary: %s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
