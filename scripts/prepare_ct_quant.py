#!/usr/bin/env python3
"""Build the CT quantitative corpus from TotalSegmentator.

    python scripts/prepare_ct_quant.py --out-dir data/processed/ct_quant

What it does
------------
1. Pairs every CT volume with its TotalSegmentator organ masks.
2. Extracts the expert **lung** mask (both lungs, the lobes and the trachea).
3. Cuts random 96x96x96 mm patches centred inside the lung and resamples each
   patch to 1 mm isotropic, so every sample covers the same amount of
   anatomy whatever the scanner's voxel size was.
4. Writes two memmaps per split: the HU patch and the **expert lung mask at
   the same 1 mm resolution**.

Why the mask is kept at 1 mm
----------------------------
The clinical numbers (LAV%, GG%, mean HU) are defined on the native CT
voxels: LAV% is "the fraction of lung voxels below -950 HU". A model that
predicts a *class* on a 2 mm grid erases that signal - one emphysematous
voxel mixed with one normal voxel in the same block averages out, and the
model ends up predicting "normal" everywhere. So the corpus keeps the 1 mm
expert mask, the model predicts the lung region, and the quantification is
the standard HU thresholding inside that region.

The model (``plugins/ct_quant``) predicts the lung mask on a (96, 48, 48)
grid - 1 mm through-plane, 2 mm in-plane - together with the local lung
attenuation and an auxiliary tissue map. Both auxiliary targets are derived
from the 1 mm patch and mask at training time, so they can never drift out
of sync with the data.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _p in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from plugins.base.memmap_dataset import MemmapWriter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("prepare_ct_quant")

#: TotalSegmentator v2 stores one binary mask per structure.
LUNG_STRUCTURES = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
    "trachea",
]

#: Fallback for the multi-label layout (label ids 3..8 are airway + lobes).
LUNG_LABELS = {
    3: "trachea",
    4: "left_upper_lobe",
    5: "left_lower_lobe",
    6: "right_upper_lobe",
    7: "right_middle_lobe",
    8: "right_lower_lobe",
}

#: Dense tissue classes used by the model.
TISSUE_NAMES = ["background", "normal", "emphysema", "ground_glass", "solid"]
TISSUE_NORMAL = 1
TISSUE_EMPHYSEMA = 2
TISSUE_GROUND_GLASS = 3
TISSUE_SOLID = 4

#: Sentinel written into the pooled HU array where a block has no lung.
NO_LUNG_HU = -3000.0

HU_MIN = -1024.0
HU_MAX = 1976.0
EMPHYSEMA_HU = -950.0
NORMAL_HU = -700.0
GROUND_GLASS_HU = -250.0

PATCH_MM = 96.0
TARGET_SPACING = 1.0  # mm, isotropic
#: The dense head predicts at 1 mm through-plane and 2 mm in-plane.
OUTPUT_SIZE = (96, 48, 48)


def label_factors(patch_size: int) -> Tuple[int, int, int]:
    """How the dense (patch-resolution) label is pooled to the output grid."""
    factors = tuple(patch_size // out for out in OUTPUT_SIZE)
    if any(patch_size % factor for factor in factors):
        raise ValueError(f"patch size {patch_size} does not fit the output grid")
    return factors


def tissue_labels(hu: np.ndarray, lung: np.ndarray) -> np.ndarray:
    """Dense tissue labels: 0 outside the lung, 1-4 inside it."""
    labels = np.zeros(hu.shape, dtype=np.uint8)
    labels[lung & (hu < EMPHYSEMA_HU)] = TISSUE_EMPHYSEMA
    labels[lung & (hu >= EMPHYSEMA_HU) & (hu < NORMAL_HU)] = TISSUE_NORMAL
    labels[lung & (hu >= NORMAL_HU) & (hu < GROUND_GLASS_HU)] = TISSUE_GROUND_GLASS
    labels[lung & (hu >= GROUND_GLASS_HU)] = TISSUE_SOLID
    return labels


def pool_hu(
    hu: np.ndarray,
    lung: np.ndarray,
    factors: Tuple[int, int, int] = (1, 2, 2),
) -> np.ndarray:
    """Average the HU inside the lung down to the model's output grid.

    Every block contributes the mean HU of its **lung** voxels; a block
    without any lung voxel gets the :data:`NO_LUNG_HU` sentinel. The
    regression target is therefore the smoothed lung attenuation itself -
    which is exactly what the LAV/GG thresholds are applied to clinically.
    """
    fd, fh, fw = factors
    d, h, w = hu.shape[0] // fd, hu.shape[1] // fh, hu.shape[2] // fw
    hu_blocks = hu.reshape(d, fd, h, fh, w, fw).astype(np.float32)
    lung_blocks = lung.reshape(d, fd, h, fh, w, fw).astype(np.float32)
    counts = lung_blocks.sum(axis=(1, 3, 5))
    sums = (hu_blocks * lung_blocks).sum(axis=(1, 3, 5))
    pooled = np.where(counts > 0, sums / np.maximum(counts, 1.0), NO_LUNG_HU)
    return pooled.astype(np.float32)


def pool_fraction(
    lung: np.ndarray,
    factors: Tuple[int, int, int] = (1, 2, 2),
) -> np.ndarray:
    """The fraction of each output-grid block that is lung."""
    fd, fh, fw = factors
    d, h, w = lung.shape[0] // fd, lung.shape[1] // fh, lung.shape[2] // fw
    blocks = lung.reshape(d, fd, h, fh, w, fw).astype(np.float32)
    return blocks.mean(axis=(1, 3, 5)).astype(np.float32)


def tissue_from_hu(pooled_hu: np.ndarray) -> np.ndarray:
    """Derive the categorical tissue label from a pooled HU map.

    The label is a pure function of the HU, so the regression target and
    the classification target can never disagree.
    """
    labels = np.zeros(pooled_hu.shape, dtype=np.uint8)
    inside = pooled_hu > NO_LUNG_HU
    labels[inside & (pooled_hu < EMPHYSEMA_HU)] = TISSUE_EMPHYSEMA
    labels[inside & (pooled_hu >= EMPHYSEMA_HU) & (pooled_hu < NORMAL_HU)] = TISSUE_NORMAL
    labels[inside & (pooled_hu >= NORMAL_HU) & (pooled_hu < GROUND_GLASS_HU)] = TISSUE_GROUND_GLASS
    labels[inside & (pooled_hu >= GROUND_GLASS_HU)] = TISSUE_SOLID
    return labels


def resample_to_isotropic(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    target: float = TARGET_SPACING,
    order: int = 1,
    output_shape: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Resample a 3D array onto an isotropic grid.

    ``output_shape`` pins the result to an exact grid, which matters for the
    patches: a 64-voxel cube at 1.5 mm has to become exactly 96 voxels at
    1 mm (the anatomy is 96 mm long), and a plain zoom would round it to
    43 - the wrong amount of anatomy.
    """
    from skimage.transform import resize

    shape = output_shape or tuple(
        max(1, int(round(size * float(s) / target)))
        for size, s in zip(volume.shape, spacing)
    )
    if output_shape is None and all(
        abs(float(s) / target - 1.0) < 1e-3 for s in spacing
    ):
        return volume
    return resize(
        volume,
        shape,
        order=order,
        mode="edge",
        anti_aliasing=False,
        preserve_range=True,
    ).astype(np.float32)


def lung_reference_metrics(
    hu: np.ndarray, lung: np.ndarray, spacing: Tuple[float, float, float]
) -> Dict[str, float]:
    """Reference volume-level quantities derived from the expert mask."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    count = int(lung.sum())
    if count == 0:
        return {"lung_volume_ml": 0.0, "lav_percent": 0.0, "gg_percent": 0.0, "mean_hu": 0.0}
    values = hu[lung]
    return {
        "lung_volume_ml": round(count * voxel_ml, 1),
        "lav_percent": round(100.0 * float((values < EMPHYSEMA_HU).sum()) / count, 3),
        "gg_percent": round(
            100.0
            * float(((values >= NORMAL_HU) & (values < GROUND_GLASS_HU)).sum())
            / count,
            3,
        ),
        "mean_hu": round(float(values.mean()), 1),
    }


@dataclass
class Subject:
    """One CT volume with its expert lung masks."""

    subject: str
    ct_path: Path
    mask_paths: List[Path] = field(default_factory=list)
    labelmap_path: Optional[Path] = None
    metadata: Dict[str, str] = field(default_factory=dict)


def read_meta_csv(root: Path) -> Dict[str, Dict[str, str]]:
    """Read the optional ``meta.csv`` shipped with the dataset."""
    for candidate in (root / "meta.csv", *root.glob("*/meta.csv")):
        if not candidate.exists():
            continue
        table: Dict[str, Dict[str, str]] = {}
        with candidate.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=";")
            for row in reader:
                subject = (row.get("image_id") or "").strip()
                if subject:
                    table[subject] = {
                        k: (v or "").strip()
                        for k, v in row.items()
                        if k is not None and k != "image_id"
                    }
        if table:
            logger.info("read %d rows of metadata from %s", len(table), candidate)
            return table
    return {}


def discover_subjects(raw_root: Path) -> List[Subject]:
    """Find every CT volume with its lung masks.

    Two layouts are supported:

    * ``<root>/sXXXX/ct.nii.gz`` + ``<root>/sXXXX/segmentations/*.nii.gz``
      (one binary mask per structure - the TotalSegmentator v2 release), and
    * ``<root>/imagesTr/imgXXXX.nii.gz`` + ``<root>/labelsTr/imgXXXX.nii.gz``
      (a single multi-label segmentation).
    """
    meta = read_meta_csv(raw_root)
    subjects: List[Subject] = []

    # Layout A: one folder per subject.
    for subject_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        ct_candidates = [
            subject_dir / "ct.nii.gz",
            subject_dir / "ct.nii",
            subject_dir / "image.nii.gz",
        ]
        ct_path = next((c for c in ct_candidates if c.exists()), None)
        if ct_path is None:
            continue
        seg_dir = subject_dir / "segmentations"
        mask_paths = []
        if seg_dir.is_dir():
            for name in LUNG_STRUCTURES:
                candidate = seg_dir / f"{name}.nii.gz"
                if candidate.exists():
                    mask_paths.append(candidate)
        if not mask_paths:
            continue
        subjects.append(
            Subject(
                subject=subject_dir.name,
                ct_path=ct_path,
                mask_paths=mask_paths,
                metadata=meta.get(subject_dir.name, {}),
            )
        )

    if subjects:
        return subjects

    # Layout B: imagesTr / labelsTr.
    index: Dict[str, Path] = {}
    for directory in ("labelsTr", "labelsTs", "labels", "segmentations"):
        candidate = raw_root / directory
        if candidate.is_dir():
            for path in candidate.glob("*.nii.gz"):
                index.setdefault(path.name, path)
    for directory in ("imagesTr", "imagesTs", "images", "volumes"):
        candidate = raw_root / directory
        if not candidate.is_dir():
            continue
        for path in sorted(candidate.glob("*.nii.gz")):
            label = index.get(path.name)
            if label is not None:
                name = path.name.replace(".nii.gz", "")
                subjects.append(
                    Subject(
                        subject=name,
                        ct_path=path,
                        labelmap_path=label,
                        metadata=meta.get(name, {}),
                    )
                )
    return subjects


def load_lung_mask(subject: Subject, shape: Tuple[int, ...]) -> np.ndarray:
    """Build the binary lung mask at the CT's native resolution."""
    import nibabel as nib

    mask = np.zeros(shape, dtype=bool)
    if subject.labelmap_path is not None:
        labels = np.asanyarray(nib.load(str(subject.labelmap_path)).dataobj)
        if labels.shape != shape:
            raise ValueError("label map and CT shapes differ")
        return np.isin(labels, list(LUNG_LABELS.keys()))

    for path in subject.mask_paths:
        data = np.asanyarray(nib.load(str(path)).dataobj)
        if data.shape != shape:
            logger.warning("skipping %s: shape mismatch", path.name)
            continue
        mask |= data > 0
    return mask


def extract_patch(
    hu: np.ndarray,
    lung: np.ndarray,
    spacing: Tuple[float, float, float],
    centre: np.ndarray,
    patch_mm: float = PATCH_MM,
    require_lung: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Cut a ``patch_mm`` cube around ``centre`` and resample it to 1 mm.

    With ``require_lung=False`` a cube *without* any lung is accepted - that
    is how the negative patches are made. They teach the network that a
    patch of abdomen, mediastinum or plain air has no lung in it, which is
    what stops the sliding-window inference from hallucinating lung.
    """
    native = [max(1, int(round(patch_mm / float(s)))) for s in spacing]
    half = [n // 2 for n in native]
    low = centre - np.array(half)
    high = low + np.array(native)
    # Keep the cube inside the volume; a lung voxel close to the border
    # simply cannot provide a full patch.
    if (low < 0).any() or (high > np.array(hu.shape)).any():
        return None
    sl = tuple(slice(int(low[d]), int(high[d])) for d in range(3))
    window = hu[sl]
    mask = lung[sl]
    if require_lung and not mask.any():
        return None
    patch_size = int(round(patch_mm / TARGET_SPACING))
    window = resample_to_isotropic(
        window, spacing, order=1, output_shape=(patch_size, patch_size, patch_size)
    )
    mask = resample_to_isotropic(
        mask.astype(np.float32),
        spacing,
        order=0,
        output_shape=(patch_size, patch_size, patch_size),
    ) > 0.5
    if window.shape != mask.shape:
        return None
    return window.astype(np.float32), mask


def choose_centres(lung: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Pick ``count`` lung voxel coordinates to centre patches on."""
    flat = np.flatnonzero(lung.reshape(-1))
    if flat.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(flat, size=min(count, flat.size), replace=False)
    return np.stack(np.unravel_index(chosen, lung.shape), axis=1)


def choose_negative_centres(
    hu: np.ndarray,
    lung: np.ndarray,
    count: int,
    seed: int,
    spacing: Tuple[float, float, float],
    patch_mm: float = PATCH_MM,
    mix: Tuple[int, int, int] = (2, 1, 1),
) -> List[Tuple[np.ndarray, str]]:
    """Pick centres for the patches that contain **no** lung.

    The sliding window of the inference covers the **whole** volume, so the
    model has to see every kind of "no lung" there is. The negative
    patches are therefore sampled from three kinds of place, in the
    proportion ``mix``:

    ``tissue`` (HU > -300)
        the mediastinum, the abdominal organs, the chest wall - the soft
        tissue that surrounds the lung.
    ``lung-like`` (-950 <= HU <= -300)
        bowel gas, stomach contents and the partial-volume edges between
        an organ and the air around it. This is the attenuation of lung
        in a place where there is no lung - the hardest negative there
        is, and the one that keeps a stomach from being counted as a
        lung.
    ``air`` (HU < -950)
        the space around the patient. The first corpus left it out on
        purpose ("a patch of pure air is not what the sliding window
        sees"), and that was wrong: the sliding window *does* see it, and
        a model that has never seen a patch of pure air calls the air
        around the patient lung - 12 litres of it on a whole-body scan.

    A candidate is only used when its cube holds no lung at all.

    Every centre comes back with the kind it was taken from, so the
    corpus records **what** the negative was.  Without that label the
    false-positive rate cannot be told apart per kind, and the whole
    point of the mix would be lost.
    """
    native = [max(1, int(round(patch_mm / float(s)))) for s in spacing]
    half = [n // 2 for n in native]
    outside = ~lung

    kinds = {
        "tissue": outside & (hu > -300.0),
        "lung_like": outside & (hu >= -950.0) & (hu <= -300.0),
        "air": outside & (hu < -950.0),
    }
    wanted = {"tissue": mix[0], "lung_like": mix[1], "air": mix[2]}
    total = sum(wanted.values()) or 1
    quota = {name: max(0, int(round(count * number / total))) for name, number in wanted.items()}

    rng = np.random.default_rng(seed)
    shape = np.array(hu.shape)

    def _pick(mask: np.ndarray, how_many: int) -> List[np.ndarray]:
        """Up to ``how_many`` candidate centres of the given kind."""
        if how_many <= 0 or not mask.any():
            return []
        flat = np.flatnonzero(mask.reshape(-1))
        order = rng.permutation(flat.size)
        found: List[np.ndarray] = []
        for index in order:
            coordinate = np.unravel_index(int(index), mask.shape)
            low = np.array(coordinate) - np.array(half)
            high = low + np.array(native)
            if (low < 0).any() or (high > shape).any():
                continue
            # The cube must not contain any lung at all.
            slices = tuple(slice(int(low[d]), int(high[d])) for d in range(3))
            if lung[slices].any():
                continue
            found.append(np.asarray(coordinate, dtype=np.int64))
            if len(found) >= how_many:
                break
        return found

    # One pool per kind, so that a deficit of one kind can be handed to
    # the others without one kind swallowing all of it.
    pools = {
        name: _pick(kinds[name], count)
        for name in ("tissue", "lung_like", "air")
    }

    chosen: List[Tuple[np.ndarray, str]] = []
    taken = {name: 0 for name in pools}
    for name in ("tissue", "lung_like", "air"):
        how_many = min(quota[name], len(pools[name]))
        chosen.extend((centre, name) for centre in pools[name][:how_many])
        taken[name] = how_many

    # The kinds that could not deliver hand their quota to the others -
    # round robin, so that a volume without bowel gas does not end up
    # with nothing but air.
    missing = count - len(chosen)
    while missing > 0:
        progressed = False
        for name in ("tissue", "lung_like", "air"):
            if missing <= 0:
                break
            if taken[name] >= len(pools[name]):
                continue
            chosen.append((pools[name][taken[name]], name))
            taken[name] += 1
            missing -= 1
            progressed = True
        if not progressed:
            break

    return chosen[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the CT quantitative corpus")
    parser.add_argument(
        "--raw-dir",
        action="append",
        default=None,
        help="dataset root (repeatable). Defaults to the TotalSegmentator folders.",
    )
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data/processed/ct_quant"))
    parser.add_argument("--patches-per-volume", type=int, default=8)
    parser.add_argument(
        "--negative-patches-per-volume",
        type=int,
        default=4,
        help=(
            "patches per volume that contain no lung at all. They stop the "
            "sliding-window inference from hallucinating lung in the "
            "mediastinum, the abdomen, the bowel or the air around the "
            "patient."
        ),
    )
    parser.add_argument(
        "--negative-mix",
        default="2,1,1",
        help=(
            "how the negative patches are spread over the three kinds of "
            "'no lung': soft tissue, lung-like attenuation (bowel gas, "
            "partial-volume edges) and plain air around the patient."
        ),
    )
    parser.add_argument("--patch-size", type=int, default=int(PATCH_MM))
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-volumes", type=int, help="use only the first N volumes")
    args = parser.parse_args()

    raw_dirs = [Path(p) for p in (args.raw_dir or [])] or [
        REPO_ROOT / "data/raw/totalsegmentator_small",
        REPO_ROOT / "data/raw/totalsegmentator",
    ]

    subjects: List[Subject] = []
    seen = set()
    for raw_dir in raw_dirs:
        if not raw_dir.is_dir():
            continue
        found = discover_subjects(raw_dir)
        if not found:
            # The archive may contain one more level of nesting.
            for child in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
                found.extend(discover_subjects(child))
        for item in found:
            if item.subject in seen:
                continue
            seen.add(item.subject)
            subjects.append(item)
        if found:
            logger.info("%s: %d subjects", raw_dir, len(found))

    if not subjects:
        logger.error("no CT volumes with lung masks found under %s", raw_dirs)
        return 1
    if args.max_volumes:
        subjects = subjects[: args.max_volumes]
    logger.info("found %d subjects with expert lung masks", len(subjects))

    # --- patient-wise split (decided before anything is read) --------------
    unique_subjects = sorted({s.subject for s in subjects})
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(unique_subjects))
    n_test = max(1, int(round(len(unique_subjects) * args.test_frac)))
    n_val = max(1, int(round(len(unique_subjects) * args.val_frac)))
    test_subjects = {unique_subjects[i] for i in order[:n_test]}
    val_subjects = {unique_subjects[i] for i in order[n_test : n_test + n_val]}
    train_subjects = set(unique_subjects) - test_subjects - val_subjects

    def split_of(subject: str) -> str:
        if subject in test_subjects:
            return "test"
        if subject in val_subjects:
            return "val"
        return "train"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {
        name: MemmapWriter(out_dir / f"{name}_data.npy", dtype=np.float16)
        for name in ("train", "val", "test")
    }
    # The expert lung mask at the same 1 mm resolution as the patch. The
    # clinical numbers are thresholded on the native voxels inside this
    # mask, so it has to be stored at full resolution.
    mask_writers = {
        name: MemmapWriter(
            out_dir / f"{name}_mask.npy",
            dtype=np.uint8,
            index_path=out_dir / f"{name}_mask_index.json",
        )
        for name in ("train", "val", "test")
    }
    counts = {"train": 0, "val": 0, "test": 0}
    negative_counts = {"train": 0, "val": 0, "test": 0}
    # How many negative patches of each kind the corpus holds.  The mix
    # is only worth anything if it lands, so the summary says what it
    # actually produced.
    negative_kinds: Dict[str, int] = {}
    reference_metrics = []
    failures = 0
    processed_subjects = []

    import nibabel as nib

    for subject in subjects:
        try:
            image = nib.load(str(subject.ct_path))
            hu = np.asanyarray(image.dataobj).astype(np.float32)
            lung = load_lung_mask(subject, hu.shape)
        except Exception as exc:
            logger.warning("skipping %s: %s", subject.subject, exc)
            failures += 1
            continue

        if not lung.any():
            logger.warning("skipping %s: no lung voxels", subject.subject)
            failures += 1
            continue

        spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
        metrics = lung_reference_metrics(hu, lung, spacing)

        # Over-sample the candidate centres: a lung that touches the edge of
        # the scan cannot supply a full 96 mm cube, so some candidates have
        # to be rejected.
        centres = choose_centres(
            lung,
            args.patches_per_volume * 4,
            zlib.crc32(subject.subject.encode()) % (2**31),
        )
        if centres.size == 0:
            failures += 1
            continue

        split = split_of(subject.subject)
        writer = writers[split]
        mask_writer = mask_writers[split]
        written = 0
        for index, centre in enumerate(centres):
            if written >= args.patches_per_volume:
                break
            extracted = extract_patch(hu, lung, spacing, centre, float(args.patch_size))
            if extracted is None:
                continue
            window, mask = extracted
            window = np.clip(window, HU_MIN, HU_MAX)
            writer.add(
                window.astype(np.float16),
                label=0,
                clinical=[],
                meta={
                    "subject": subject.subject,
                    "patch": index,
                    "kind": "lung",
                    **subject.metadata,
                },
            )
            mask_writer.add(
                mask.astype(np.uint8),
                label=0,
                clinical=[],
                meta={},
            )
            written += 1

        # The negative patches: cubes without any lung.
        negatives = 0
        if args.negative_patches_per_volume > 0:
            mix = tuple(int(part) for part in str(args.negative_mix).split(","))
            if len(mix) != 3:
                raise SystemExit("--negative-mix needs three numbers")
            negative_centres = choose_negative_centres(
                hu,
                lung,
                args.negative_patches_per_volume * 4,
                zlib.crc32(subject.subject.encode()) % (2**31) + 1,
                spacing,
                float(args.patch_size),
                mix=mix,
            )
            for index, (centre, negative_kind) in enumerate(negative_centres):
                if negatives >= args.negative_patches_per_volume:
                    break
                extracted = extract_patch(
                    hu,
                    lung,
                    spacing,
                    centre,
                    float(args.patch_size),
                    require_lung=False,
                )
                if extracted is None:
                    continue
                window, mask = extracted
                if mask.any():
                    continue
                window = np.clip(window, HU_MIN, HU_MAX)
                writer.add(
                    window.astype(np.float16),
                    label=0,
                    clinical=[],
                    meta={
                        "subject": subject.subject,
                        "patch": 1000 + index,
                        "kind": "negative",
                        # Which kind of "no lung" this patch is: soft
                        # tissue, lung-like attenuation or plain air.
                        "negative_kind": negative_kind,
                        **subject.metadata,
                    },
                )
                mask_writer.add(
                    mask.astype(np.uint8),
                    label=0,
                    clinical=[],
                    meta={},
                )
                negatives += 1
                negative_kinds[negative_kind] = negative_kinds.get(negative_kind, 0) + 1

        counts[split] += written
        negative_counts[split] += negatives
        processed_subjects.append(subject.subject)
        reference_metrics.append({"subject": subject.subject, **metrics})
        logger.info(
            "%s: %d patches (%d negative) | lung %.0f ml | LAV %.1f %% | GG %.1f %% | mean %.0f HU",
            subject.subject,
            written,
            negatives,
            metrics["lung_volume_ml"],
            metrics["lav_percent"],
            metrics["gg_percent"],
            metrics["mean_hu"],
        )

    for writer in writers.values():
        if writer.entries:
            writer.close()
    for writer in mask_writers.values():
        if writer.entries:
            writer.close()

    summary = {
        "source": "TotalSegmentator v2.0.1 (Zenodo)",
        "license": "CC BY 4.0",
        "patch_size_mm": args.patch_size,
        "spacing_mm": TARGET_SPACING,
        "output_grid": list(OUTPUT_SIZE),
        "tissue_names": TISSUE_NAMES,
        "no_lung_sentinel": NO_LUNG_HU,
        "regression_target": "mean lung HU per output-grid block",
        "mask_target": "expert lung mask at 1 mm; the model predicts it on the output grid",
        "hu_bands": {
            "emphysema": f"< {EMPHYSEMA_HU}",
            "normal": f"{EMPHYSEMA_HU} .. {NORMAL_HU}",
            "ground_glass": f"{NORMAL_HU} .. {GROUND_GLASS_HU}",
            "solid": f">= {GROUND_GLASS_HU}",
        },
        "volumes": len(processed_subjects),
        "volumes_failed": failures,
        "patches_per_volume": args.patches_per_volume,
        "negative_patches_per_volume": args.negative_patches_per_volume,
        "negative_mix": str(args.negative_mix),
        "negative_kinds": {
            "tissue": negative_kinds.get("tissue", 0),
            "lung_like": negative_kinds.get("lung_like", 0),
            "air": negative_kinds.get("air", 0),
        },
        "splits": {
            name: {
                "samples": counts[name],
                "negative_samples": negative_counts[name],
                "subjects": len(
                    {s for s in processed_subjects if split_of(s) == name}
                ),
                "data": f"{name}_data.npy",
                "index": f"{name}_index.json",
                "mask": f"{name}_mask.npy",
                "mask_index": f"{name}_mask_index.json",
            }
            for name in ("train", "val", "test")
        },
        "subjects": {
            "train": sorted(train_subjects),
            "val": sorted(val_subjects),
            "test": sorted(test_subjects),
        },
        "reference_metrics": reference_metrics,
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "wrote %s - %s (negatives: %s, kinds: %s)",
        out_dir / "prep_summary.json",
        {name: counts[name] for name in counts},
        {name: negative_counts[name] for name in negative_counts},
        summary["negative_kinds"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
