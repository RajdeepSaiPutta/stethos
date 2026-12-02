#!/usr/bin/env python3
"""Acquire the TCIA NSCLC-Radiomics (Lung1) cohort.

This is the one openly licensed, no-registration cohort that carries
**real survival outcomes** for a pulmonary population, so it is what the
prognostication model is trained on:

* 422 non-small-cell lung cancer patients
* a thin-slice chest CT series per patient (52 230 images in total)
* the radiotherapy structure set (RTSTRUCT) with the gross tumour volume
* a clinical table with age, sex, TNM stage, histology and - the label -
  survival time in days plus the death event

Everything comes from The Cancer Imaging Archive over plain HTTPS:

    series index : https://services.cancerimagingarchive.net/nbia-api/services/v1/
    image archive: .../getImage?SeriesInstanceUID=<uid>   (a ZIP per series)
    clinical     : https://www.cancerimagingarchive.net/wp-content/uploads/
                   NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv

The download is resumable: a series that is already on disk and opens as a
valid ZIP is skipped, so the script can be re-run after an interruption.

    python scripts/acquire_nsclc.py --list
    python scripts/acquire_nsclc.py --patients 50      # smoke test
    python scripts/acquire_nsclc.py                    # the full cohort
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from acquire_data import (  # noqa: E402
    RAW_ROOT,
    USER_AGENT,
    load_manifest,
    save_manifest,
    sha256_of,
)

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
CLINICAL_URL = (
    "https://www.cancerimagingarchive.net/wp-content/uploads/"
    "NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv"
)
SERIES_INDEX_URL = f"{NBIA}/getSeries?Collection=NSCLC-Radiomics&format=json"
IMAGE_URL = f"{NBIA}/getImage?SeriesInstanceUID="

OUT_DIR = RAW_ROOT / "nsclc_radiomics"
CLINICAL_PATH = OUT_DIR / "Lung1.clinical.csv"
INDEX_PATH = OUT_DIR / "series_index.json"


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        return resp.read()


def fetch_series_index() -> List[dict]:
    """The series inventory of the collection (cached on disk)."""
    if INDEX_PATH.exists():
        try:
            return json.loads(INDEX_PATH.read_text())
        except json.JSONDecodeError:
            pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = _get(SERIES_INDEX_URL, timeout=180)
    series = json.loads(payload.decode("utf-8"))
    INDEX_PATH.write_text(json.dumps(series, indent=1))
    return series


def fetch_clinical(required: bool = True) -> Optional[Path]:
    """The Lung1 clinical table (age, stage, survival time, death event).

    The table lives on the web site of the archive, which is not always
    reachable: the image service (``services.cancerimagingarchive.net``)
    and the web site (``www.cancerimagingarchive.net``) are two
    different hosts. The **images** do not need the table - the plan is
    built from the series index - so a run that only wants the images
    (a slice for the gate, a case for a manual check) carries on
    without it and says so.

    Only the **training** needs the table: the survival times and the
    event flags are the labels.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CLINICAL_PATH.exists() and CLINICAL_PATH.stat().st_size > 1000:
        return CLINICAL_PATH
    try:
        payload = _get(CLINICAL_URL, timeout=120)
    except Exception as exc:
        if required:
            raise
        print(
            f"  the clinical table is not reachable ({exc}) - the images will "
            f"be fetched without it. The table is the label of the model: a "
            f"training run needs it."
        )
        return None
    CLINICAL_PATH.write_bytes(payload)
    return CLINICAL_PATH


def plan(series: List[dict], patients: Optional[int]) -> List[dict]:
    """One CT series and one RTSTRUCT per patient."""
    by_patient: Dict[str, Dict[str, dict]] = {}
    for item in series:
        modality = item.get("Modality")
        if modality not in ("CT", "RTSTRUCT"):
            continue
        patient = item.get("PatientID")
        uid = item.get("SeriesInstanceUID")
        if not patient or not uid:
            continue
        slot = by_patient.setdefault(patient, {})
        if modality == "CT":
            # Exactly one CT series per patient in this collection, but keep
            # the largest one in case that ever changes.
            current = slot.get("CT")
            if current is None or item.get("ImageCount", 0) > current.get("ImageCount", 0):
                slot["CT"] = item
        else:
            slot["RTSTRUCT"] = item
    entries = []
    for patient, slot in sorted(by_patient.items()):
        if "CT" not in slot:
            continue
        entries.append(
            {
                "patient": patient,
                "ct": slot["CT"],
                "rtstruct": slot.get("RTSTRUCT"),
            }
        )
    if patients:
        entries = entries[:patients]
    return entries


def _download_series(item: dict, dest: Path, retries: int = 4) -> Optional[Path]:
    """Download one series as a ZIP; skip it when it is already complete."""
    if dest.exists() and dest.stat().st_size > 0:
        try:
            with zipfile.ZipFile(dest) as archive:
                if archive.namelist():
                    return dest
        except zipfile.BadZipFile:
            pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = IMAGE_URL + item["SeriesInstanceUID"]
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300, context=_ssl_context()) as resp:
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
            os.replace(tmp, dest)
            return dest
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            if attempt == retries:
                print(f"  [fail] {dest.name}: {exc}")
                return None
            time.sleep(5 * attempt)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire the TCIA NSCLC-Radiomics cohort")
    parser.add_argument("--patients", type=int, help="only the first N patients")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list", action="store_true", help="show the plan and exit")
    parser.add_argument("--clinical-only", action="store_true")
    parser.add_argument(
        "--without-clinical",
        action="store_true",
        help="fetch only the images - the clinical table is the label of the "
        "model and is only needed to train it",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clinical = fetch_clinical(required=not args.without_clinical)
    if clinical is not None:
        print(f"clinical table: {clinical} ({clinical.stat().st_size:,} bytes)")

    series = fetch_series_index()
    entries = plan(series, args.patients)
    images = sum(e["ct"].get("ImageCount", 0) for e in entries)
    print(f"patients: {len(entries)} | CT images: {images:,}")
    if args.list or args.clinical_only:
        return 0

    manifest = load_manifest()
    tasks = []
    for entry in entries:
        patient = entry["patient"]
        tasks.append((entry["ct"], OUT_DIR / patient / "ct.zip"))
        if entry["rtstruct"]:
            tasks.append((entry["rtstruct"], OUT_DIR / patient / "rtstruct.zip"))

    done = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_download_series, item, dest): (item, dest)
            for item, dest in tasks
        }
        for future in as_completed(futures):
            item, dest = futures[future]
            result = future.result()
            done += 1
            if result is None:
                continue
            key = f"nsclc_radiomics/{dest.parent.name}/{dest.name}"
            if key not in manifest:
                manifest[key] = {
                    "source": IMAGE_URL + item["SeriesInstanceUID"],
                    "bytes": result.stat().st_size,
                    "sha256": sha256_of(result),
                    "acquired": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "collection": "NSCLC-Radiomics",
                    "patient": dest.parent.name,
                    "modality": item.get("Modality"),
                    "series_instance_uid": item.get("SeriesInstanceUID"),
                    "image_count": item.get("ImageCount"),
                }
            elapsed = max(1e-6, time.time() - started)
            rate = done / elapsed
            remaining = (len(tasks) - done) / max(rate, 1e-6)
            print(
                f"  [{done}/{len(tasks)}] {dest.parent.name}/{dest.name} "
                f"({dest.stat().st_size / 1e6:.1f} MB) - {rate * 60:.1f}/min, "
                f"~{remaining / 60:.0f} min left",
                flush=True,
            )
            if done % 25 == 0:
                save_manifest(manifest)

    if clinical is not None:
        manifest["nsclc_radiomics/clinical.csv"] = {
            "source": CLINICAL_URL,
            "bytes": clinical.stat().st_size,
            "sha256": sha256_of(clinical),
            "acquired": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "collection": "NSCLC-Radiomics",
        }
    save_manifest(manifest)
    print(f"done -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
