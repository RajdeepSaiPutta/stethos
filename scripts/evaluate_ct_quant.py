"""Volume-level validation of the CT quantitative model.

    python scripts/evaluate_ct_quant.py --split test --limit 12

The patch-level metrics of the training run are not enough: the clinical
product runs the model over a **whole CT**, with a sliding window, and the
question that matters is whether the reported lung volume, LAV % and GG %
match the expert segmentation of that scan.

The reference is the TotalSegmentator lung-lobe segmentation of the same
scan - the same masks the corpus was built from. The script therefore
answers three questions per scan:

* how much lung does the model find compared to the expert,
* how much of the predicted lung is really lung (Dice), and
* do the clinical numbers (LAV %, GG %, mean HU) agree.

Only the **test** subjects of the corpus are used by default, so the number
is an honest held-out measurement. The report is written to
``runs/ct_quant/volume_validation.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.model_manager import ModelManager  # noqa: E402
from plugins.ct_quant.plugin import (  # noqa: E402
    EMPHYSEMA_HU,
    GROUND_GLASS_HU,
    NORMAL_HU,
    CTQuantPlugin,
    _normalise,
    _resample_isotropic,
    _upsample,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("evaluate_ct_quant")

CORPUS_DIR = REPO_ROOT / "data" / "processed" / "ct_quant"
MODEL_DIR = REPO_ROOT / "python" / "models"
TOTALSEG_ROOT = REPO_ROOT / "data" / "raw" / "totalsegmentator" / (
    "Totalsegmentator_dataset_v201"
)

#: The structures of the TotalSegmentator archive that make up the lung.
LUNG_FILES = (
    "lung_upper_lobe_left",
    "lung_upper_lobe_right",
    "lung_lower_lobe_left",
    "lung_lower_lobe_right",
    "lung_middle_lobe_left",
    "lung_middle_lobe_right",
)


def expert_lung(subject: Path) -> Optional[np.ndarray]:
    """The expert lung mask of one subject, at its native resolution."""
    import nibabel as nib

    mask = None
    for name in LUNG_FILES:
        path = subject / "segmentations" / f"{name}.nii.gz"
        if not path.exists():
            continue
        data = np.asanyarray(nib.load(str(path)).dataobj)
        binary = data > 0
        mask = binary if mask is None else (mask | binary)
    return mask


def reference_metrics(
    hu: np.ndarray, lung: np.ndarray, voxel_ml: float
) -> Dict[str, float]:
    """The clinical numbers of the expert mask (the ground truth)."""
    if not lung.any():
        return {}
    values = hu[lung]
    return {
        "lung_volume_ml": round(float(lung.sum()) * voxel_ml, 1),
        "lav_percent": round(
            100.0 * float((values < EMPHYSEMA_HU).sum()) / values.size, 2
        ),
        "gg_percent": round(
            100.0
            * float(((values >= NORMAL_HU) & (values < GROUND_GLASS_HU)).sum())
            / values.size,
            2,
        ),
        "mean_hu": round(float(values.mean()), 1),
    }


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    intersection = float((prediction & truth).sum())
    denominator = float(prediction.sum()) + float(truth.sum())
    if denominator == 0:
        return float("nan")
    return 2.0 * intersection / denominator


def subjects_of_split(split: str) -> List[str]:
    """The subjects of a corpus split, in the order of the index."""
    index_path = CORPUS_DIR / f"{split}_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} is missing - prepare the corpus first")
    entries = json.loads(index_path.read_text())
    subjects: List[str] = []
    for entry in entries:
        subject = str((entry.get("meta") or {}).get("subject", ""))
        if subject and subject not in subjects:
            subjects.append(subject)
    return subjects


def study_types() -> Dict[str, str]:
    """The study type of every subject of the archive."""
    import csv

    meta = TOTALSEG_ROOT / "meta.csv"
    types: Dict[str, str] = {}
    if not meta.exists():
        return types
    with meta.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            types[row.get("image_id", "")] = row.get("study_type", "")
    return types


def evaluate_subject(
    plugin: CTQuantPlugin,
    subject: str,
    study_type: str,
) -> Optional[Dict[str, object]]:
    """Run the model over one whole scan and compare it with the expert."""
    import nibabel as nib

    folder = TOTALSEG_ROOT / subject
    scan = folder / "ct.nii.gz"
    if not scan.exists():
        return None
    reference = expert_lung(folder)
    if reference is None or not reference.any():
        return None

    image = nib.load(str(scan))
    hu = np.asanyarray(image.dataobj).astype(np.float32)
    spacing = tuple(float(z) for z in image.header.get_zooms()[:3])

    started = time.time()
    preprocessed = plugin.preprocess(_input_for(scan))
    raw = plugin.infer(preprocessed, {})
    output = plugin.postprocess(raw, {})
    elapsed = time.time() - started

    # The predicted lung on the same 1 mm grid as the reference. The
    # plugin cleans the probability map up (the patient envelope and the
    # component filter), and that cleaned mask is what it reports, so it
    # is what has to be measured.
    volume = preprocessed["volume"]
    mask = _upsample(raw.get("mask_clean", raw["mask"]), order=0) > 0.5
    reference_1mm = _resample_isotropic(
        reference.astype(np.float32), spacing, order=0
    ) > 0.5
    if reference_1mm.shape != mask.shape or volume.shape != mask.shape:
        # The resampling rounds the grid, so the three arrays can be one
        # voxel apart. They are cropped to the shape they all share -
        # including the HU volume, which is indexed with the mask.
        depth = min(mask.shape[0], reference_1mm.shape[0], volume.shape[0])
        height = min(mask.shape[1], reference_1mm.shape[1], volume.shape[1])
        width = min(mask.shape[2], reference_1mm.shape[2], volume.shape[2])
        mask = mask[:depth, :height, :width]
        reference_1mm = reference_1mm[:depth, :height, :width]
        volume = volume[:depth, :height, :width]

    voxel_ml = 0.001  # the plugin resamples to 1 mm isotropic
    truth = reference_metrics(volume, reference_1mm, voxel_ml)
    model = output.results if output.success else {}

    false_positive = float((mask & ~reference_1mm).sum()) * voxel_ml
    false_negative = float((~mask & reference_1mm).sum()) * voxel_ml

    return {
        "subject": subject,
        "study_type": study_type,
        "success": bool(output.success),
        "error": output.error,
        "seconds": round(elapsed, 1),
        "model": {
            "lung_volume_ml": model.get("lung_volume_ml"),
            "lav_percent": model.get("lav_percent"),
            "gg_percent": model.get("gg_percent"),
            "mean_hu": model.get("mean_hu"),
        },
        "reference": truth,
        "dice": round(dice(mask, reference_1mm), 4),
        "false_positive_ml": round(false_positive, 1),
        "false_negative_ml": round(false_negative, 1),
        "volume_error_ml": round(
            float((model.get("lung_volume_ml") or 0.0) - truth.get("lung_volume_ml", 0.0)),
            1,
        ),
        "lav_error": _difference(model.get("lav_percent"), truth.get("lav_percent")),
        "gg_error": _difference(model.get("gg_percent"), truth.get("gg_percent")),
        "mean_hu_error": _difference(model.get("mean_hu"), truth.get("mean_hu")),
    }


def _difference(model: Optional[float], truth: Optional[float]) -> Optional[float]:
    if model is None or truth is None:
        return None
    return round(float(model) - float(truth), 2)


def _input_for(path: Path):
    from plugins.base import InferenceInput

    return InferenceInput(modality="ct_quant", data_path=str(path))


def aggregate(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """The summary of the evaluation."""

    def values(key: str) -> List[float]:
        return [
            float(row[key])
            for row in rows
            if row.get(key) is not None and np.isfinite(float(row[key]))
        ]

    def stats(key: str) -> Dict[str, float]:
        data = values(key)
        if not data:
            return {}
        return {
            "mean": round(float(np.mean(data)), 3),
            "median": round(float(np.median(data)), 3),
            "std": round(float(np.std(data)), 3),
            "min": round(float(np.min(data)), 3),
            "max": round(float(np.max(data)), 3),
        }

    return {
        "scans": len(rows),
        "failed": sum(1 for row in rows if not row.get("success")),
        "dice": stats("dice"),
        "volume_error_ml": stats("volume_error_ml"),
        "lav_error": stats("lav_error"),
        "gg_error": stats("gg_error"),
        "mean_hu_error": stats("mean_hu_error"),
        "false_positive_ml": stats("false_positive_ml"),
        "false_negative_ml": stats("false_negative_ml"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the CT model on whole scans")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=10, help="how many scans to score")
    parser.add_argument(
        "--study-type",
        default="",
        help="only score the scans whose study type contains this text (e.g. chest)",
    )
    parser.add_argument("--model", default="ct_quant_v2")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "runs" / "ct_quant" / "volume_validation.json"),
    )
    args = parser.parse_args()

    subjects = subjects_of_split(args.split)
    types = study_types()
    if args.study_type:
        needle = args.study_type.lower()
        subjects = [
            subject
            for subject in subjects
            if needle in (types.get(subject, "") or "").lower()
        ]
    subjects = subjects[: args.limit]
    if not subjects:
        logger.error("no subjects to score")
        return 1

    manager = ModelManager(MODEL_DIR)
    plugin = CTQuantPlugin(model_key=args.model, model_manager=manager)
    plugin.load_model()

    rows: List[Dict[str, object]] = []
    for index, subject in enumerate(subjects, start=1):
        row = evaluate_subject(plugin, subject, types.get(subject, ""))
        if row is None:
            logger.warning("%s: skipped (no expert mask)", subject)
            continue
        rows.append(row)
        logger.info(
            "%d/%d %s (%s): dice %.3f | volume %s ml vs %s ml | LAV %s %% vs %s %%",
            index,
            len(subjects),
            subject,
            row["study_type"],
            row["dice"] or float("nan"),
            (row["model"] or {}).get("lung_volume_ml"),
            (row["reference"] or {}).get("lung_volume_ml"),
            (row["model"] or {}).get("lav_percent"),
            (row["reference"] or {}).get("lav_percent"),
        )

    report = {
        "model": args.model,
        "split": args.split,
        "study_type_filter": args.study_type,
        "scans": rows,
        "summary": aggregate(rows),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("summary: %s", json.dumps(report["summary"], indent=2))
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
