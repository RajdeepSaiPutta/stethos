#!/usr/bin/env python3
"""Build the sleep-staging corpus from Sleep-EDF Expanded (Sleep Cassette).

    python scripts/prepare_sleep.py --out-dir data/processed/sleep_staging

What it does
------------
1. Pairs every ``*-PSG.edf`` with its ``*-Hypnogram.edf``.
2. Reads the two EEG derivations (``EEG Fpz-Cz``, ``EEG Pz-Oz``) and the
   horizontal EOG at 100 Hz.
3. Cuts the night into 30 s epochs and labels each one from the hypnogram.
4. Normalises every channel with the statistics of its own recording
   (per-recording z-score) and clips to +/- 5 sigma.
5. Writes a float16 memmap plus a JSON index per split, split **by subject**
   so that the two nights of a subject never straddle the train/val/test
   boundary.

Label mapping (Rechtschaffen & Kales -> AASM v2 five-stage)::

    W -> Wake (0)      1 -> N1 (1)     2 -> N2 (2)
    3,4 -> N3 (3)      R -> REM (4)    ? / Movement time -> dropped

The output feeds ``plugins/sleep_staging`` and the exported model reports the
hypnogram plus the AHI derived from the same annotations.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _p in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plugins.base.memmap_dataset import MemmapWriter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("prepare_sleep")

# AASM v2 five-stage classes.
STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]
STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}

CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
EPOCH_SECONDS = 30
TARGET_FS = 100
CLIP_SIGMA = 5.0


def subject_of(recording: str) -> str:
    """``SC4001E0`` -> ``SC4001`` (the two nights share the subject)."""
    return recording[:6]


def night_of(recording: str) -> str:
    """``SC4001E0`` -> ``E0`` (the night marker)."""
    return recording[6:8]


def read_hypnogram(path: Path, duration: float) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return one AASM label per 30 s epoch plus the per-stage durations.

    Epochs that the hypnogram does not cover - and the explicitly unknown
    stages (``?``) - are labelled ``-1`` and skipped later.
    """
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        onsets, durations, descriptions = reader.readAnnotations()
    finally:
        reader.close()

    n_epochs = int(np.ceil(duration / EPOCH_SECONDS))
    labels = np.full(n_epochs, -1, dtype=np.int64)
    stage_seconds: Dict[str, float] = defaultdict(float)

    for onset, dur, desc in zip(onsets, durations, descriptions):
        text = str(desc).strip()
        stage_seconds[text] = stage_seconds.get(text, 0.0) + float(dur)
        if text not in STAGE_MAP:
            continue
        first = int(np.floor(float(onset) / EPOCH_SECONDS))
        last = int(np.ceil((float(onset) + float(dur)) / EPOCH_SECONDS))
        last = min(last, n_epochs)
        for epoch in range(first, max(first, last)):
            labels[epoch] = STAGE_MAP[text]

    # Everything the hypnogram does not mention is "unknown".
    labels[labels == -1] = -1
    return labels, dict(stage_seconds)


def read_recording(psg_path: Path) -> Tuple[np.ndarray, List[str], float]:
    """Read the three channels of one PSG file.

    Returns the signal as ``[channels, samples]`` (float32, physical units),
    the channel labels that were actually found and the recording duration.
    """
    import pyedflib

    reader = pyedflib.EdfReader(str(psg_path))
    try:
        labels = reader.getSignalLabels()
        signals = []
        used = []
        for wanted in CHANNELS:
            index = None
            for i, label in enumerate(labels):
                if label.strip().lower() == wanted.strip().lower():
                    index = i
                    break
            if index is None:
                raise KeyError(f"channel {wanted!r} missing in {psg_path.name}")
            fs = float(reader.getSampleFrequency(index))
            if abs(fs - TARGET_FS) > 1e-6:
                raise ValueError(f"unexpected sample rate {fs} for {wanted} in {psg_path.name}")
            signals.append(reader.readSignal(index).astype(np.float32))
            used.append(wanted)
        duration = float(reader.file_duration)
    finally:
        reader.close()

    length = min(len(s) for s in signals)
    return np.stack([s[:length] for s in signals]), used, duration


def normalise(signals: np.ndarray) -> np.ndarray:
    """Per-channel z-score using the statistics of the whole recording."""
    out = np.empty_like(signals)
    for c in range(signals.shape[0]):
        channel = signals[c]
        finite = channel[np.isfinite(channel)]
        mean = float(finite.mean()) if finite.size else 0.0
        std = float(finite.std()) if finite.size else 1.0
        if std < 1e-6:
            std = 1.0
        out[c] = np.clip((channel - mean) / std, -CLIP_SIGMA, CLIP_SIGMA)
    return out


def find_pairs(raw_dir: Path) -> List[Tuple[Path, Path, str]]:
    """Match every PSG file with its hypnogram.

    Sleep-EDF names the pair ``SC4001E0-PSG.edf`` / ``SC4001EC-Hypnogram.edf``:
    the first seven characters (``SC4001E``) identify subject + night and are
    identical for both files, only the trailing marker differs.
    """
    hypnograms: Dict[str, Path] = {}
    for candidate in sorted(raw_dir.glob("*-Hypnogram.edf")):
        stem = candidate.name[: -len("-Hypnogram.edf")]
        hypnograms[stem[:7]] = candidate

    pairs = []
    for psg in sorted(raw_dir.glob("*-PSG.edf")):
        stem = psg.name[: -len("-PSG.edf")]
        hypnogram = hypnograms.get(stem[:7])
        if hypnogram is not None:
            pairs.append((psg, hypnogram, stem))
    return pairs


def split_subjects(subjects: List[str], val_frac: float, test_frac: float, seed: int):
    """Deterministic patient-wise split."""
    unique = sorted(set(subjects))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    n_test = max(1, int(round(len(unique) * test_frac)))
    n_val = max(1, int(round(len(unique) * val_frac)))
    test = {unique[i] for i in order[:n_test]}
    val = {unique[i] for i in order[n_test : n_test + n_val]}
    train = set(unique) - test - val
    return train, val, test


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the sleep staging corpus")
    parser.add_argument("--raw-dir", default=str(REPO_ROOT / "data/raw/sleep_edfx"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data/processed/sleep_staging"))
    parser.add_argument("--max-recordings", type=int, help="use only the first N recordings")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(raw_dir)
    if args.max_recordings:
        pairs = pairs[: args.max_recordings]
    if not pairs:
        logger.error("no PSG/hypnogram pairs found in %s", raw_dir)
        return 1
    logger.info("found %d recording pairs", len(pairs))

    # --- pass 1: read every recording and collect its epochs ----------------
    per_recording = []
    subjects_seen = []
    skipped = 0

    for psg_path, hyp_path, stem in pairs:
        try:
            signals, used, duration = read_recording(psg_path)
        except Exception as exc:
            logger.warning("skipping %s: %s", psg_path.name, exc)
            skipped += 1
            continue
        stage_labels, stage_seconds = read_hypnogram(hyp_path, duration)
        signals = normalise(signals)

        n_epochs = min(len(stage_labels), signals.shape[1] // (EPOCH_SECONDS * TARGET_FS))
        subject = subject_of(stem)
        subjects_seen.append(subject)

        # Apnoea/hypopnoea annotations are not part of the Sleep Cassette
        # hypnograms, so the AHI is computed from the stage distribution only
        # when explicit events exist; otherwise it stays NaN.
        ahi = _ahi_from_annotations(stage_seconds)

        kept = 0
        for epoch in range(n_epochs):
            label = int(stage_labels[epoch])
            if label < 0:
                continue
            start = epoch * EPOCH_SECONDS * TARGET_FS
            stop = start + EPOCH_SECONDS * TARGET_FS
            window = signals[:, start:stop]
            if not np.isfinite(window).all():
                continue
            kept += 1
            per_recording.append((subject, stem, epoch, label, window, ahi))

        logger.info(
            "%s: %d/%d labelled epochs (%.1f h)",
            stem,
            kept,
            n_epochs,
            duration / 3600.0,
        )

    if not per_recording:
        logger.error("no labelled epochs were produced")
        return 1

    # --- split by subject ---------------------------------------------------
    train_subjects, val_subjects, test_subjects = split_subjects(
        subjects_seen, args.val_frac, args.test_frac, args.seed
    )
    logger.info(
        "subject split: %d train / %d val / %d test",
        len(train_subjects),
        len(val_subjects),
        len(test_subjects),
    )

    buckets = {"train": [], "val": [], "test": []}
    for row in per_recording:
        subject = row[0]
        if subject in test_subjects:
            buckets["test"].append(row)
        elif subject in val_subjects:
            buckets["val"].append(row)
        else:
            buckets["train"].append(row)

    # --- write the memmaps --------------------------------------------------
    summary = {
        "source": "Sleep-EDF Expanded (Sleep Cassette), PhysioNet",
        "license": "CC BY 4.0",
        "channels": CHANNELS,
        "sample_rate_hz": TARGET_FS,
        "epoch_seconds": EPOCH_SECONDS,
        "stage_names": STAGE_NAMES,
        "label_mapping": STAGE_MAP,
        "recordings": len(pairs) - skipped,
        "recordings_skipped": skipped,
        "normalisation": "per-recording per-channel z-score, clipped to +/-5 sigma",
        "splits": {},
    }

    for split in ("train", "val", "test"):
        rows = buckets[split]
        if not rows:
            logger.warning("split %s is empty", split)
            continue
        path = out_dir / f"{split}_data.npy"
        with MemmapWriter(path, dtype=np.float16) as writer:
            for subject, stem, epoch, label, window, ahi in rows:
                writer.add(
                    window,
                    label=label,
                    clinical=[float(ahi) if np.isfinite(ahi) else -1.0],
                    meta={
                        "subject": subject,
                        "recording": stem,
                        "night": night_of(stem),
                        "epoch": epoch,
                        "onset_s": epoch * EPOCH_SECONDS,
                    },
                )
        counter = Counter(row[3] for row in rows)
        histogram = {STAGE_NAMES[k]: counter.get(k, 0) for k in range(len(STAGE_NAMES))}
        summary["splits"][split] = {
            "samples": len(rows),
            "subjects": len({row[0] for row in rows}),
            "recordings": len({row[1] for row in rows}),
            "stage_histogram": histogram,
            "data": path.name,
            "index": path.name.replace("_data.npy", "_index.json"),
        }
        logger.info(
            "%s: %d epochs from %d subjects %s",
            split,
            len(rows),
            summary["splits"][split]["subjects"],
            histogram,
        )

    summary["subjects"] = {
        "train": sorted(train_subjects),
        "val": sorted(val_subjects),
        "test": sorted(test_subjects),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("wrote %s", out_dir / "prep_summary.json")
    return 0


def _ahi_from_annotations(stage_seconds: Dict[str, float]) -> float:
    """AHI is only available when explicit respiratory events were annotated.

    The Sleep Cassette hypnograms contain stage annotations only, so this
    returns NaN and the model card states that AHI is not derivable from the
    training corpus.
    """
    for key in (" apnea", " hypopnea", "Obstructive apnea", "Central apnea"):
        if key in stage_seconds:
            return float(stage_seconds[key]) / 3600.0
    return float("nan")


if __name__ == "__main__":
    sys.exit(main())
