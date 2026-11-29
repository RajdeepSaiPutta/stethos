#!/usr/bin/env python3
"""Build the NSCLC survival corpus from the TCIA NSCLC-Radiomics cohort.

    python scripts/prepare_prognostication.py

What it does
------------
1. Reads every patient of the Lung1 collection that has a CT series, an
   RTSTRUCT and a row in the clinical table.
2. Converts the CT series into a HU volume.
3. Rasterises the **gross tumour volume** (GTV) contours of the RTSTRUCT
   onto the CT grid - this is the clinical ground truth of the tumour.
4. Computes the radiomic features (volume, surface, sphericity, intensity
   statistics, texture) and the lung features (volume, mean HU, emphysema
   index) with the *same code* the sidecar uses at inference time.
5. Joins them with the clinical table and writes the survival label
   (``Survival.time`` in days and ``deadstatus.event``).

Output
------
``data/processed/prognostication/features.csv``
    One row per patient: the feature vector, the survival time and the
    event indicator, plus the patient identifier.
``data/processed/prognostication/summary.json``
    The cohort description, the feature names and the data-quality notes.

The split is patient-wise and is done inside the trainer (5-fold
cross-validation), so no patient ever appears in two folds.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _p in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from plugins.prognostication.features import (  # noqa: E402
    FEATURE_NAMES,
    ClinicalRecord,
    extract_features,
    feature_vector,
    histology_indicators,
    read_ct_zip,
    read_rtstruct_zip,
    rasterise_contours,
    stage_ordinal,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("prepare_prognostication")

RAW_DIR = REPO_ROOT / "data" / "raw" / "nsclc_radiomics"
CLINICAL_PATH = RAW_DIR / "Lung1.clinical.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "prognostication"


def _optional_float(value: Optional[str]) -> float:
    """Parse a number that may be missing.

    A missing clinical value stays **missing** (``nan``) instead of being
    silently turned into a zero: an age of 0 or a T-stage of 0 is a real
    (and wrong) clinical statement, and the model would learn from it. The
    trainer imputes the missing values with the median of the training
    fold, so nothing is fabricated at the corpus level.
    """
    text = (value or "").strip()
    if not text or text.upper() == "NA":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def load_clinical(path: Path = CLINICAL_PATH) -> Dict[str, ClinicalRecord]:
    """Read the Lung1 clinical table into patient records."""
    records: Dict[str, ClinicalRecord] = {}
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run scripts/acquire_nsclc.py first"
        )
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            patient = (row.get("PatientID") or "").strip()
            if not patient:
                continue
            try:
                survival = float(row.get("Survival.time", "") or 0.0)
            except ValueError:
                continue
            event = int(float(row.get("deadstatus.event", "0") or 0))
            if survival <= 0:
                continue
            gender = (row.get("gender") or "").strip().lower()
            age = _optional_float(row.get("age"))
            t_stage = _optional_float(row.get("clinical.T.Stage"))
            n_stage = _optional_float(row.get("Clinical.N.Stage"))
            m_stage = _optional_float(row.get("Clinical.M.Stage"))
            stage = (row.get("Overall.Stage") or "").strip()
            stage_group = stage_ordinal(stage) if stage and stage.upper() != "NA" else float(
                "nan"
            )
            records[patient] = ClinicalRecord(
                patient_id=patient,
                age=age,
                male=1.0 if gender.startswith("m") else 0.0,
                t_stage=t_stage,
                n_stage=n_stage,
                m_stage=m_stage,
                stage_group=stage_group,
                survival_days=survival,
                event=event,
                histology=(row.get("Histology") or "").strip(),
            )
    return records


def process_patient(
    patient_dir: Path, record: ClinicalRecord
) -> Optional[Dict[str, object]]:
    """Extract the features of one patient, or ``None`` when it fails."""
    ct_path = patient_dir / "ct.zip"
    rt_path = patient_dir / "rtstruct.zip"
    if not ct_path.exists():
        return None

    try:
        volume = read_ct_zip(ct_path)
    except Exception as exc:  # pragma: no cover - depends on the archive
        logger.warning("%s: could not read the CT (%s)", record.patient_id, exc)
        return None

    tumour_mask = None
    if rt_path.exists():
        try:
            contours = read_rtstruct_zip(rt_path)
            tumour_mask = rasterise_contours(contours, volume)
        except Exception as exc:  # pragma: no cover - depends on the archive
            logger.warning("%s: could not read the RTSTRUCT (%s)", record.patient_id, exc)
            tumour_mask = None

    if tumour_mask is None or not tumour_mask.any():
        # Without the tumour there is no imaging prognostic signal at all;
        # the patient is kept with an empty tumour mask so the clinical part
        # of the model can still be trained, but the flag is recorded.
        tumour_mask = np.zeros(volume.shape, dtype=bool)
        has_tumour = 0
    else:
        has_tumour = 1

    values = extract_features(volume, tumour_mask, record)
    row: Dict[str, object] = {
        "patient_id": record.patient_id,
        "survival_days": record.survival_days,
        "event": record.event,
        "age": record.age,
        "male": record.male,
        "stage_group": record.stage_group,
        "histology": record.histology,
        "has_tumour": has_tumour,
        "ct_slices": int(volume.shape[0]),
        "ct_spacing_mm": round(float(volume.spacing[0]), 4),
        "manufacturer": str(volume.metadata.get("manufacturer", "")),
        "contrast": int(bool(volume.metadata.get("contrast", False))),
    }
    for name in FEATURE_NAMES:
        row[name] = float(values.get(name, 0.0))
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the NSCLC survival corpus")
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, help="only the first N patients")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clinical = load_clinical(raw_dir / "Lung1.clinical.csv")
    logger.info("clinical records: %d", len(clinical))

    patient_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if args.limit:
        patient_dirs = patient_dirs[: args.limit]

    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows: List[Dict[str, object]] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for patient_dir in patient_dirs:
            record = clinical.get(patient_dir.name)
            if record is None:
                continue
            futures[pool.submit(process_patient, patient_dir, record)] = record
        for index, future in enumerate(as_completed(futures), start=1):
            record = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # pragma: no cover
                logger.warning("%s: failed (%s)", record.patient_id, exc)
                continue
            if row is None:
                continue
            rows.append(row)
            if index % 25 == 0:
                elapsed = time.time() - started
                logger.info(
                    "%d/%d patients (%.1f s)", index, len(futures), elapsed
                )

    rows.sort(key=lambda item: str(item["patient_id"]))
    if not rows:
        logger.error("no patients could be processed")
        return 1

    columns = (
        ["patient_id"]
        + FEATURE_NAMES
        + ["survival_days", "event", "has_tumour", "ct_slices", "ct_spacing_mm",
           "manufacturer", "contrast", "histology"]
    )
    out_csv = out_dir / "features.csv"
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})

    survival = np.asarray([float(row["survival_days"]) for row in rows])
    events = np.asarray([int(row["event"]) for row in rows])
    with_tumour = sum(int(row["has_tumour"]) for row in rows)
    summary = {
        "patients": len(rows),
        "events": int(events.sum()),
        "event_rate": round(float(events.mean()), 4),
        "with_tumour_mask": with_tumour,
        "survival_days": {
            "min": round(float(survival.min()), 1),
            "median": round(float(np.median(survival)), 1),
            "max": round(float(survival.max()), 1),
        },
        "feature_names": FEATURE_NAMES,
        "source": {
            "collection": "TCIA NSCLC-Radiomics (Lung1)",
            "license": "CC BY-NC 3.0",
            "citation": (
                "Aerts HJWL et al. Data from the NCI/TCIA lung cancer "
                "collection (NSCLC-Radiomics). The Cancer Imaging Archive; 2014."
            ),
            "url": "https://www.cancerimagingarchive.net/collection/nsclc-radiomics/",
        },
        "notes": [
            "Survival time is in days from the CT study date; the event "
            "indicator is 1 for death and 0 for censoring.",
            "The tumour mask comes from the radiotherapy structure set (GTV). "
            "At inference time the same mask has to be supplied, or the "
            "model falls back to the clinical features only.",
            "The lung mask is computed classically (threshold + connected "
            "components), not by a neural network.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "wrote %s (%d patients, %d events)", out_csv, len(rows), int(events.sum())
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
