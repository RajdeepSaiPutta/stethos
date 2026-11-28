#!/usr/bin/env python3
"""Prepare the CT emphysema corpus as a float16 memmap.

Source: the Computed Tomography Emphysema Database (University of
Copenhagen) - 115 HRCT slices from 39 subjects with radiologist consensus
labels (normal / centrilobular / paraseptal / panlobular) and severity
grades, plus 168 manually annotated 61x61 patches.

Output (under ``data/processed/ct_emphysema/``)::

    train_data.npy / train_index.json
    val_data.npy   / val_index.json
    test_data.npy  / test_index.json

Every sample is a 256x256 lung-window normalised slice stored as float16, so
the corpus costs ~15 MB and never enters RAM as a whole.

Usage::

    python scripts/prepare_ct_emphysema.py
    python scripts/prepare_ct_emphysema.py --raw-dir data/raw/emphysema_db \
        --out-dir data/processed/ct_emphysema
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base.memmap_dataset import MemmapIndexEntry, MemmapWriter  # noqa: E402

PATTERN_NAMES = ["normal", "centrilobular", "paraseptal", "panlobular"]
PATTERN_CODES = {1: 0, 2: 1, 3: 2, 4: 3}
LOCATION_CODES = {"top": 0, "middle": 1, "bottom": 2}

LUNG_WINDOW = (-1000.0, -400.0)  # classic lung window in HU
OUT_OF_FOV = -3024  # scanner padding value used in this dataset
TARGET_SIZE = 256


def normalize_hu(volume: np.ndarray) -> np.ndarray:
    """Clip HU to the lung window and scale to [0, 1]."""
    hu = volume.astype(np.float32)
    hu[hu <= OUT_OF_FOV] = -1000.0  # outside the field of view is air
    hu = np.clip(hu, -1024.0, 1976.0)
    lo, hi = LUNG_WINDOW
    scaled = (hu - lo) / (hi - lo)
    return np.clip(scaled, 0.0, 1.0).astype(np.float16)


def crop_to_body(image: np.ndarray, margin: int = 8) -> np.ndarray:
    """Crop the scanner padding away, keeping the body region."""
    body = image > (OUT_OF_FOV + 1)
    if not body.any():
        return image
    rows = np.where(body.any(axis=1))[0]
    cols = np.where(body.any(axis=0))[0]
    r0 = max(0, rows[0] - margin)
    r1 = min(image.shape[0], rows[-1] + margin + 1)
    c0 = max(0, cols[0] - margin)
    c1 = min(image.shape[1], cols[-1] + margin + 1)
    return image[r0:r1, c0:c1]


def resize_square(image: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """Resize to ``size`` x ``size`` (bilinear, aspect ratio not preserved)."""
    if image.shape[0] == size and image.shape[1] == size:
        return image
    try:
        from skimage.transform import resize

        return resize(
            image,
            (size, size),
            order=1,
            mode="edge",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float16)
    except ImportError:
        import torch
        import torch.nn.functional as F

        tensor = torch.from_numpy(image.astype(np.float32))[None, None]
        resized = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
        return resized[0, 0].numpy().astype(np.float16)


def read_csv_map(path: Path) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    if not path.exists():
        return mapping
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                mapping[row[0].strip()] = int(row[1].strip())
            except ValueError:
                continue
    return mapping


def read_lines(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_slices(raw_dir: Path) -> List[Dict]:
    """Load the 115 labelled HRCT slices."""
    import tifffile

    slice_dir = raw_dir / "slices"
    labels = read_csv_map(raw_dir / "slice_labels.csv")
    severities = read_csv_map(raw_dir / "slice_severity.csv")

    records: List[Dict] = []
    for path in sorted(slice_dir.glob("*.tiff")):
        stem = path.stem
        subject, _, location = stem.partition("_")
        code = labels.get(f"{subject}_{location}")
        if code is None:
            continue
        volume = tifffile.imread(path)
        cropped = crop_to_body(volume)
        resized = resize_square(cropped)
        records.append(
            {
                "sample": normalize_hu(resized),
                "label": PATTERN_CODES[code],
                "clinical": [float(severities.get(f"{subject}_{location}", 0))],
                "meta": {
                    "patient_id": subject,
                    "location": location,
                    "source": path.name,
                    "kind": "slice",
                },
            }
        )
    return records


def load_patches(raw_dir: Path) -> List[Dict]:
    """Load the 168 annotated patches."""
    import tifffile

    patch_dir = raw_dir / "patches"
    label_path = raw_dir / "patch_labels.csv"
    subject_path = raw_dir / "patch_subjects.csv"
    if not patch_dir.is_dir() or not label_path.exists() or not subject_path.exists():
        return []

    labels = [int(x.strip()) for x in read_lines(label_path) if x.strip().isdigit()]
    subjects = read_lines(subject_path)
    records: List[Dict] = []
    for idx, path in enumerate(sorted(patch_dir.glob("patch*.tiff"), key=lambda p: int(p.stem[5:]))):
        if idx >= len(labels) or idx >= len(subjects):
            break
        volume = tifffile.imread(path)
        resized = resize_square(volume)
        records.append(
            {
                "sample": normalize_hu(resized),
                "label": PATTERN_CODES[labels[idx]],
                "clinical": [0.0],
                "meta": {
                    "patient_id": subjects[idx],
                    "location": "patch",
                    "source": path.name,
                    "kind": "patch",
                },
            }
        )
    return records


def split_by_subject(records: List[Dict], seed: int = 42) -> Dict[str, List[Dict]]:
    """Patient-wise split - every subject stays entirely in one split."""
    by_subject: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        by_subject[record["meta"]["patient_id"]].append(record)

    subjects = sorted(by_subject)
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)

    total = len(subjects)
    n_test = max(1, int(round(total * 0.15)))
    n_val = max(1, int(round(total * 0.15)))
    assignment = {
        "test": subjects[:n_test],
        "val": subjects[n_test : n_test + n_val],
        "train": subjects[n_test + n_val :],
    }

    splits: Dict[str, List[Dict]] = {}
    for split, subject_ids in assignment.items():
        selected: List[Dict] = []
        for subject in subject_ids:
            selected.extend(by_subject[subject])
        splits[split] = selected
    return splits


def write_split(out_dir: Path, split: str, records: List[Dict]) -> Tuple[Path, Path]:
    data_path = out_dir / f"{split}_data.npy"
    with MemmapWriter(data_path, dtype=np.float16) as writer:
        for record in records:
            writer.add(
                record["sample"],
                label=record["label"],
                clinical=record["clinical"],
                meta=record["meta"],
            )
    index_path = data_path.with_name(f"{split}_index.json")
    return data_path, index_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=str(REPO_ROOT / "data/raw/emphysema_db"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data/processed/ct_emphysema"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-patches", action="store_true", help="use slices only")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (raw_dir / "slices").is_dir():
        print(f"ERROR: no slices found under {raw_dir}. Run scripts/acquire_data.py first.")
        return 1

    print(f"reading slices from {raw_dir}")
    slices = load_slices(raw_dir)
    print(f"  {len(slices)} labelled slices")
    patches = [] if args.no_patches else load_patches(raw_dir)
    print(f"  {len(patches)} labelled patches")

    records = slices + patches
    splits = split_by_subject(records, seed=args.seed)

    summary = {
        "seed": args.seed,
        "target_size": TARGET_SIZE,
        "lung_window": list(LUNG_WINDOW),
        "pattern_names": PATTERN_NAMES,
        "splits": {},
    }
    for split, items in splits.items():
        data_path, index_path = write_split(out_dir, split, items)
        subjects = sorted({item["meta"]["patient_id"] for item in items})
        labels = [item["label"] for item in items]
        summary["splits"][split] = {
            "samples": len(items),
            "subjects": len(subjects),
            "bytes": data_path.stat().st_size,
            "label_histogram": {PATTERN_NAMES[i]: labels.count(i) for i in range(len(PATTERN_NAMES))},
        }
        print(
            f"  {split:<5} {len(items):>4} samples | {len(subjects):>3} subjects | "
            f"{data_path.stat().st_size / 1e6:.1f} MB -> {data_path.name}"
        )
        print(f"        labels: {summary['splits'][split]['label_histogram']}")

    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_dir / 'prep_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
