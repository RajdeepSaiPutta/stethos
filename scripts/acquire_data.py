#!/usr/bin/env python3
"""Acquire the Stethos training corpora from public, no-registration sources.

Every dataset is downloaded once into ``data/raw/`` and then verified against
a SHA-256 manifest. Training and inference then run entirely from the local
NVMe - no network access is needed once ``acquire_data.py`` has finished.

    python scripts/acquire_data.py --list
    python scripts/acquire_data.py --dataset emphysema_db
    python scripts/acquire_data.py --dataset sleep_edfx --limit 80
    python scripts/acquire_data.py --all
    python scripts/acquire_data.py --verify

Design notes
------------
* Downloads resume (HTTP Range) and retry on transient failures.
* Every file is recorded in ``data/raw/manifest.json`` with its source URL,
  byte count, SHA-256 and acquisition timestamp, so a run is reproducible.
* Archives are extracted in place and the original archive is kept unless
  ``--keep-archives`` is not passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("STETHOS_DATA_ROOT", REPO_ROOT / "data"))
RAW_ROOT = DATA_ROOT / "raw"
MANIFEST_PATH = RAW_ROOT / "manifest.json"

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) StethosDataAcquirer/1.0"
CHUNK = 1 << 20


# ---------------------------------------------------------------------------
# dataset catalogue
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    name: str
    description: str
    modality: str
    license: str
    citation: str
    urls: List[str] = field(default_factory=list)
    # Per-file downloads are discovered at runtime (directory listings).
    listing_url: Optional[str] = None
    listing_pattern: Optional[str] = None
    listing_group: Optional[str] = None
    extract: bool = True
    approx_gb: float = 0.0
    # Optional explicit file names: {"<url>": "<local filename>"}
    filenames: Dict[str, str] = field(default_factory=dict)


DATASETS: Dict[str, DatasetSpec] = {
    "sleep_edfx": DatasetSpec(
        name="sleep_edfx",
        description=(
            "Sleep-EDF Expanded (Sleep Cassette subset): 153 overnight PSG "
            "recordings with AASM hypnograms, from the PhysioNet Sleep-EDF "
            "database. Used for 5-stage sleep staging and AHI estimation."
        ),
        modality="sleep_staging",
        license="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        citation=(
            "Kemp B, Ahonen K, et al. Sleep-EDF Expanded. PhysioNet (2018). "
            "https://physionet.org/content/sleep-edfx/1.0.0/"
        ),
        listing_url="https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/",
        listing_pattern=r'href="(SC[^"]+\.edf)"',
        extract=False,
        approx_gb=8.0,
    ),
    "msd_lung": DatasetSpec(
        name="msd_lung",
        description=(
            "Medical Segmentation Decathlon Task06_Lung: 63 labelled chest CT "
            "volumes (NIfTI, HU values) with tumour masks plus 32 unlabelled "
            "test volumes. The corpus for the classical CV pipeline and for "
            "tumour-aware CT validation. Note: this release carries tumour "
            "masks only - lung masks come from TotalSegmentator."
        ),
        modality="ct_ild,ct_emphysema,classical_cv",
        license="CC BY 4.0 (Medical Segmentation Decathlon)",
        citation=(
            "Antonelli S, et al. The Medical Segmentation Decathlon. "
            "Nat Commun 13, 1153 (2022). https://medicaldecathlon.com"
        ),
        urls=["https://msd-for-monai.s3-us-west-2.amazonaws.com/Task06_Lung.tar"],
        extract=True,
        approx_gb=9.2,
    ),
    "covid_ct": DatasetSpec(
        name="covid_ct",
        description=(
            "COVID-19 CT Lung and Infection Segmentation Dataset: 20 HRCT "
            "volumes with expert lung and infection masks. Used as the "
            "expert-annotated validation set for parenchymal abnormality "
            "quantification."
        ),
        modality="ct_ild,ct_emphysema",
        license="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        citation=(
            "Ma J, et al. COVID-19 CT Lung and Infection Segmentation Dataset. "
            "Zenodo; 2020. https://zenodo.org/records/3757476"
        ),
        urls=[
            "https://zenodo.org/api/records/3757476/files/COVID-19-CT-Seg_20cases.zip/content",
            "https://zenodo.org/api/records/3757476/files/Lung_and_Infection_Mask.zip/content",
        ],
        extract=True,
        approx_gb=1.2,
    ),
    "emphysema_db": DatasetSpec(
        name="emphysema_db",
        description=(
            "Computed Tomography Emphysema Database: 115 HRCT slices from 39 "
            "subjects with radiologist consensus labels (normal / "
            "centrilobular / paraseptal / panlobular) and severity grades, "
            "plus 168 annotated 61x61 patches."
        ),
        modality="ct_emphysema",
        license=(
            "Free for research and educational use; redistribution and "
            "commercial use not permitted (University of Copenhagen)"
        ),
        citation=(
            "Sorensen L, Shaker SB, de Bruijne M. Quantitative Analysis of "
            "Pulmonary Emphysema using Local Binary Patterns. IEEE TMI 29(2):559-569, 2010."
        ),
        urls=[
            "https://sid.erda.dk/share_redirect/gCWWgc8puP",  # slices.zip
            "https://sid.erda.dk/share_redirect/Er1XzGfJkW",  # slice_labels.csv
            "https://sid.erda.dk/share_redirect/DnyEd9puAQ",  # slice_severity.csv
            "https://sid.erda.dk/share_redirect/fmSzCQthUa",  # subjects.csv
            "https://sid.erda.dk/share_redirect/fsdKGD7u3N",  # patches.zip
            "https://sid.erda.dk/share_redirect/DZhUS7zj0a",  # patch_labels.csv
            "https://sid.erda.dk/share_redirect/eARcqnjiNN",  # patch_subjects.csv
        ],
        filenames={
            "https://sid.erda.dk/share_redirect/gCWWgc8puP": "slices.zip",
            "https://sid.erda.dk/share_redirect/Er1XzGfJkW": "slice_labels.csv",
            "https://sid.erda.dk/share_redirect/DnyEd9puAQ": "slice_severity.csv",
            "https://sid.erda.dk/share_redirect/fmSzCQthUa": "subjects.csv",
            "https://sid.erda.dk/share_redirect/fsdKGD7u3N": "patches.zip",
            "https://sid.erda.dk/share_redirect/DZhUS7zj0a": "patch_labels.csv",
            "https://sid.erda.dk/share_redirect/eARcqnjiNN": "patch_subjects.csv",
        },
        extract=True,
        approx_gb=0.04,
    ),
    "totalsegmentator": DatasetSpec(
        name="totalsegmentator",
        description=(
            "TotalSegmentator CT dataset: 1228 chest CTs with 117 organ "
            "structures. Provides high-quality lung masks for emphysema "
            "quantification (LAV%) and organ-aware context for the CT models."
        ),
        modality="ct_emphysema,classical_cv",
        license="CC BY 4.0",
        citation=(
            "Wasserthal J, et al. TotalSegmentator: Robust Segmentation of "
            "104 Anatomical Structures in CT Images. Radiol AI 2023."
        ),
        urls=[
            "https://zenodo.org/api/records/10047292/files/Totalsegmentator_dataset_v201.zip/content",
        ],
        extract=True,
        approx_gb=23.6,
    ),
    "totalsegmentator_small": DatasetSpec(
        name="totalsegmentator_small",
        description=(
            "Small subset of the TotalSegmentator CT dataset: 102 subjects "
            "with the same expert organ masks. Used first so the CT "
            "quantitative pipeline can be built and validated before the "
            "full 1228-subject archive finishes downloading."
        ),
        modality="ct_emphysema,classical_cv",
        license="CC BY 4.0",
        citation=(
            "Wasserthal J, et al. TotalSegmentator: Robust Segmentation of "
            "104 Anatomical Structures in CT Images. Radiol AI 2023."
        ),
        urls=[
            "https://zenodo.org/api/records/10047263/files/Totalsegmentator_dataset_small_v201.zip/content",
        ],
        extract=True,
        approx_gb=3.3,
    ),
    "dpi_watch": DatasetSpec(
        name="dpi_watch",
        description=(
            "DPI-Watch: an inhaler sound dataset. 71 recordings (44.1 kHz) of "
            "dry-powder-inhaler use from 7 adults, manually segmented into "
            "actuation, inhalation and exhalation events, including technique "
            "errors (missed actuation, weak or short inhalation). Used for "
            "the inhaler adherence and technique model."
        ),
        modality="adherence",
        license="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        citation=(
            "Shariat Panah D, Franciosi A, McCarthy C, Hines A. DPI-Watch: An "
            "Inhaler Sound Dataset. Zenodo; 2025. "
            "https://doi.org/10.5281/zenodo.15221786"
        ),
        urls=[
            "https://zenodo.org/api/records/15221786/files/DPI-Watch.zip/content",
        ],
        filenames={
            "https://zenodo.org/api/records/15221786/files/DPI-Watch.zip/content": (
                "DPI-Watch.zip"
            ),
        },
        extract=True,
        approx_gb=0.21,
    ),
    "inhaler_flow": DatasetSpec(
        name="inhaler_flow",
        description=(
            "Inhaler audio and flow data from 20 healthy participants doing 15 "
            "inhalations each through a placebo Ellipta DPI at five different "
            "inspiratory flow rates. Each record carries the participant, the "
            "flow-rate group, the spirometry flow signal and the acoustic "
            "envelope - the reference for inhaler technique quality."
        ),
        modality="adherence",
        license="CC0 1.0 Universal (public domain dedication)",
        citation=(
            "Taylor TE, Lacalle Muls H, Costello RW, Reilly RJ. Estimation of "
            "inhalation flow profile using audio-based methods to assess "
            "inhaler medication adherence. PLOS ONE 13(1):e0191330, 2018."
        ),
        urls=[
            "https://zenodo.org/api/records/5016951/files/TAYLOR_INHALER_AUDIO_FLOW_DATA.mat/content",
        ],
        filenames={
            "https://zenodo.org/api/records/5016951/files/TAYLOR_INHALER_AUDIO_FLOW_DATA.mat/content": (
                "TAYLOR_INHALER_AUDIO_FLOW_DATA.mat"
            ),
        },
        extract=False,
        approx_gb=0.47,
    ),
    "backbones": DatasetSpec(
        name="backbones",
        description=(
            "Frozen backbone weights mirrored locally: torchvision ResNet3D-18 "
            "(CT fallback), timm AudioMAE (breath/adherence) and the Med3D "
            "ResNet-50 weights when available. After this download the models "
            "run fully offline."
        ),
        modality="ct_ild,breath_sounds,adherence",
        license="Per-model licences (torchvision / Meta AI / MONAI)",
        citation="See the individual model cards.",
        urls=[
            "https://download.pytorch.org/models/r3d_18-b3b3357e.pth",
        ],
        extract=False,
        approx_gb=0.2,
    ),
    "sprsound": DatasetSpec(
        name="sprsound",
        description=(
            "SPRSound: the released respiratory-sound database of the IEEE "
            "BioCAS Respiratory Sound Track Challenges. 3 554 recordings from "
            "385 patients, each annotated with the adventitious sounds it "
            "contains and the interval they occupy. The corpus for the breath "
            "classifier, which replaces a model trained on synthetic waveforms."
        ),
        modality="breath_sounds",
        license="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        citation=(
            "Ni Q, Zhang Y, Wang X, et al. The released respiratory sound "
            "database for the IEEE BioCAS Respiratory Sound Track Challenges. "
            "Zenodo; 2022. https://doi.org/10.5281/zenodo.6286593"
        ),
        urls=[
            "https://codeload.github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound/tar.gz/refs/heads/main",
        ],
        filenames={
            "https://codeload.github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound/tar.gz/refs/heads/main": (
                "sprsound.tar.gz"
            ),
        },
        extract=True,
        approx_gb=2.1,
    ),
}


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def load_manifest() -> Dict[str, dict]:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def save_manifest(manifest: Dict[str, dict]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def _ssl_context() -> ssl.SSLContext:
    """SSL context with the most complete CA bundle available.

    Some dataset hosts (university / national archive domains) use root
    certificates that are missing from the minimal system store, so prefer
    ``certifi`` when it is installed and fall back to the system defaults.
    """
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _request(url: str, offset: int = 0):
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=90, context=_ssl_context())


def download(url: str, dest: Path, retries: int = 4) -> Path:
    """Download ``url`` to ``dest`` with resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already present ({dest.stat().st_size:,} bytes)")
        return dest

    for attempt in range(1, retries + 1):
        offset = dest.stat().st_size if dest.exists() else 0
        try:
            with _request(url, offset) as resp:
                total = resp.headers.get("Content-Length")
                total = int(total) + offset if total else None
                mode = "ab" if offset and resp.status == 206 else "wb"
                if mode == "wb":
                    offset = 0
                done = offset
                start = time.time()
                with open(dest, mode) as fh:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = 100.0 * done / total
                            speed = done / max(1e-6, time.time() - start) / 1e6
                            print(
                                f"\r  {dest.name}: {done / 1e6:,.0f}/{total / 1e6:,.0f} MB "
                                f"({pct:.1f}%) {speed:.1f} MB/s",
                                end="",
                                flush=True,
                            )
                        else:
                            print(f"\r  {dest.name}: {done / 1e6:,.0f} MB", end="", flush=True)
            print()
            return dest
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
            wait = min(60, 5 * attempt)
            print(f"\n  ! attempt {attempt}/{retries} failed for {url}: {exc}")
            if attempt == retries:
                # curl uses a different CA bundle and sometimes succeeds where
                # urllib does not - give it one chance before giving up.
                if _download_with_curl(url, dest):
                    return dest
                raise
            time.sleep(wait)
    raise RuntimeError(f"could not download {url}")


def _download_with_curl(url: str, dest: Path) -> bool:
    """Fallback download using the system curl (different CA bundle)."""
    curl = shutil.which("curl")
    if not curl:
        return False
    print(f"  retrying with curl: {url}")
    cmd = [curl, "-L", "--fail", "--retry", "3", "--connect-timeout", "30", "-o", str(dest), url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"  ! curl failed: {exc}")
        return False
    if result.returncode != 0:
        print(f"  ! curl failed: {result.stderr.strip()[:300]}")
        return False
    return dest.exists() and dest.stat().st_size > 0


def discover_listing(spec: DatasetSpec, limit: Optional[int] = None) -> List[str]:
    """Resolve the file list for datasets served as a directory listing."""
    if not spec.listing_url:
        return []
    with _request(spec.listing_url) as resp:
        html = resp.read().decode("utf-8", "replace")
    names = re.findall(spec.listing_pattern or r'href="([^"]+)"', html)
    names = sorted(set(names))
    if limit:
        # Keep PSG + hypnogram pairs together so annotations stay matched.
        names = names[: limit * 2]
    base = spec.listing_url.rsplit("/", 1)[0] + "/"
    return [base + name for name in names]


def extract_archive(path: Path) -> None:
    """Extract a downloaded archive next to itself."""
    out_dir = path.parent / (path.name.split(".")[0] or path.stem)
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"  [skip] {out_dir.name} already extracted")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  extracting {path.name} -> {out_dir}")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            zf.extractall(out_dir)
    elif path.name.endswith(".tar") or path.suffixes[-2:] == [".tar", ".gz"]:
        with tarfile.open(path) as tf:
            tf.extractall(out_dir, filter="data")
    else:
        print(f"  ! unknown archive format, leaving as-is: {path.name}")
        return
    marker.write_text("ok\n")


# ---------------------------------------------------------------------------
# dataset acquisition
# ---------------------------------------------------------------------------


def acquire(name: str, limit: Optional[int] = None, keep_archives: bool = True) -> None:
    spec = DATASETS[name]
    target_dir = RAW_ROOT / spec.name
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    print(f"\n=== {spec.name} ===")
    print(f"  {spec.description}")
    print(f"  modality: {spec.modality} | approx {spec.approx_gb} GB")

    urls: List[str] = list(spec.urls)
    if spec.listing_url:
        print(f"  discovering files from {spec.listing_url}")
        discovered = discover_listing(spec, limit)
        print(f"  found {len(discovered)} files")
        urls.extend(discovered)

    for url in urls:
        filename = spec.filenames.get(url)
        if not filename:
            filename = url.rstrip("/").split("/")[-1].split("?")[0]
            if not filename or "." not in filename:
                filename = f"download_{abs(hash(url)) % 10**8}.bin"
            if filename.endswith(".bin"):
                filename = url.split("/files/")[-1].split("/")[0] if "/files/" in url else filename

        dest = target_dir / filename
        # Clean up anonymous downloads from an earlier run once we know the
        # real file name.
        if not dest.exists():
            for stale in sorted(target_dir.glob("download_*.bin")):
                if stale.stat().st_size == 0:
                    stale.unlink(missing_ok=True)
        try:
            download(url, dest)
        except Exception as exc:
            print(f"  !! failed: {url} ({exc})")
            continue

        digest = sha256_of(dest)
        manifest[f"{spec.name}/{filename}"] = {
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": digest,
            "acquired_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": spec.name,
        }
        save_manifest(manifest)

        if spec.extract and dest.suffix in (".zip", ".tar", ".gz"):
            try:
                extract_archive(dest)
            except Exception as exc:
                print(f"  !! extraction failed for {filename}: {exc}")
            if not keep_archives:
                dest.unlink(missing_ok=True)

    meta = {
        "name": spec.name,
        "description": spec.description,
        "modality": spec.modality,
        "license": spec.license,
        "citation": spec.citation,
        "acquired_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": sorted(k for k in manifest if k.startswith(f"{spec.name}/")),
    }
    (target_dir / "DATASET_INFO.json").write_text(json.dumps(meta, indent=2))
    print(f"  done -> {target_dir}")


def verify() -> int:
    manifest = load_manifest()
    if not manifest:
        print("manifest is empty - nothing to verify")
        return 1
    failures = 0
    for rel, entry in sorted(manifest.items()):
        path = RAW_ROOT / rel
        if not path.exists():
            print(f"MISSING {rel}")
            failures += 1
            continue
        size = path.stat().st_size
        if size != entry["bytes"]:
            print(f"SIZE MISMATCH {rel}: {size} != {entry['bytes']}")
            failures += 1
            continue
        digest = sha256_of(path)
        if digest != entry["sha256"]:
            print(f"HASH MISMATCH {rel}")
            failures += 1
            continue
        print(f"ok  {rel}")
    print(f"\n{len(manifest) - failures}/{len(manifest)} files verified")
    return 1 if failures else 0


def list_datasets() -> None:
    print(f"{'name':<18}{'modality':<32}{'GB':>7}  description")
    for spec in DATASETS.values():
        print(f"{spec.name:<18}{spec.modality:<32}{spec.approx_gb:>7.2f}  {spec.description[:60]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list the available datasets")
    parser.add_argument("--dataset", action="append", help="dataset name (repeatable)")
    parser.add_argument("--all", action="store_true", help="download every dataset")
    parser.add_argument("--limit", type=int, help="limit the number of recordings for listing datasets")
    parser.add_argument("--verify", action="store_true", help="verify the local manifest")
    parser.add_argument("--no-keep-archives", action="store_true", help="delete archives after extraction")
    parser.add_argument("--root", type=str, help="override the data root")
    args = parser.parse_args()

    global DATA_ROOT, RAW_ROOT, MANIFEST_PATH
    if args.root:
        DATA_ROOT = Path(args.root)
        RAW_ROOT = DATA_ROOT / "raw"
        MANIFEST_PATH = RAW_ROOT / "manifest.json"

    if args.list:
        list_datasets()
        return 0
    if args.verify:
        return verify()

    names: List[str] = []
    if args.all:
        names = list(DATASETS)
    if args.dataset:
        names.extend(args.dataset)
    if not names:
        parser.print_help()
        return 2

    for name in names:
        if name not in DATASETS:
            print(f"unknown dataset: {name} (use --list)")
            return 2
    for name in names:
        acquire(name, limit=args.limit, keep_archives=not args.no_keep_archives)
    return 0


if __name__ == "__main__":
    sys.exit(main())
