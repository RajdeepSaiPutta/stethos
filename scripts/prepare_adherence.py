#!/usr/bin/env python3
"""Build the inhaler adherence corpora from the two public datasets.

Two corpora come out of this script, both in the project's standard
float16 memmap + JSON index layout:

``<out-dir>/events``
    One 64 x 128 log-mel window per annotated inhaler event. The corpus is
    the **DPI-Watch** dataset (Zenodo 15221786, CC BY 4.0): 71 recordings
    of dry-powder-inhaler use from 7 adults, manually segmented into
    activation, inhalation and exhalation. Windows taken from the gaps
    between the annotations become the *background* class. The split is
    **by subject**, so no recording of a test subject is ever seen in
    training.

``<out-dir>/technique``
    One 65-dimensional envelope feature vector per recorded inhalation
    with the measured peak inspiratory flow as the target. The corpus is
    the inhaler audio + spirometry flow data of Taylor et al. (Zenodo
    5016951, CC0): 20 participants, 287 inhalations at three flow rates.
    The split is **by participant**.

    python scripts/prepare_adherence.py --out-dir data/processed/adherence
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.adherence.audio import (  # noqa: E402
    SAMPLE_RATE,
    WINDOW_SECONDS,
    envelope_features,
    load_audio,
    log_mel,
    resample,
)
from plugins.adherence.model import EVENT_INDEX, EVENT_NAMES  # noqa: E402
from plugins.base.memmap_dataset import MemmapWriter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("prepare_adherence")

DPI_WATCH_ROOT = REPO_ROOT / "data/raw/dpi_watch/DPI-Watch/DPI-Watch"
FLOW_MAT = REPO_ROOT / "data/raw/inhaler_flow/TAYLOR_INHALER_AUDIO_FLOW_DATA.mat"

WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
#: Ignore annotated segments shorter than this (a click is short).
MIN_SEGMENT_SECONDS = 0.25
#: Background windows drawn per recording.
BACKGROUND_PER_RECORDING = 4


def _subject_split(subject: str) -> str:
    """Patient-wise split of the seven DPI-Watch subjects."""
    if subject == "5":
        return "test"
    if subject == "6":
        return "val"
    return "train"


def _participant_split(participant: int, participants: List[int]) -> str:
    """Patient-wise split of the twenty flow participants."""
    if participant in participants[-3:]:
        return "test"
    if participant in participants[-6:-3]:
        return "val"
    return "train"


def _window_around(signal: np.ndarray, centre: int, half: int) -> np.ndarray:
    """A window centred on ``centre``, zero-padded at the edges."""
    start = centre - half
    end = centre + half
    window = np.zeros(2 * half, dtype=np.float32)
    src_start = max(0, start)
    src_end = min(signal.size, end)
    if src_end > src_start:
        window[src_start - start : src_end - start] = signal[src_start:src_end]
    return window


def build_event_corpus(out_dir: Path) -> Dict:
    """The log-mel event corpus from DPI-Watch."""
    metadata = DPI_WATCH_ROOT / "metadata.csv"
    if not metadata.exists():
        raise FileNotFoundError(
            f"{metadata} is missing - run scripts/acquire_data.py --dataset dpi_watch first"
        )

    annotations: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    subject_of: Dict[str, str] = {}
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["filename"].strip()
            annotations[name].append(
                (
                    int(row["start_index"]),
                    int(row["end_index"]),
                    row["label"].strip().lower(),
                )
            )
            subject_of[name] = row["subject_num"].strip()

    writers = {
        split: MemmapWriter(out_dir / f"{split}_data.npy", dtype=np.float16)
        for split in ("train", "val", "test")
    }
    counts = defaultdict(int)
    label_counts: Dict[str, int] = defaultdict(int)
    skipped = 0

    for name in sorted(annotations):
        path = DPI_WATCH_ROOT / name
        if not path.exists():
            skipped += 1
            continue
        samples, rate = load_audio(path)
        signal = resample(samples, rate, SAMPLE_RATE)
        subject = subject_of[name]
        split = _subject_split(subject)

        spans = []
        for start, end, label in annotations[name]:
            label = "activation" if label == "activation" else label
            if label not in EVENT_INDEX:
                continue
            duration = (end - start) / float(rate)
            if duration < MIN_SEGMENT_SECONDS:
                continue
            # Convert the annotation into the resampled timeline.
            new_start = int(round(start * SAMPLE_RATE / float(rate)))
            new_end = int(round(end * SAMPLE_RATE / float(rate)))
            centre = (new_start + new_end) // 2
            # The corpus stores the **waveform** of the window, not the
            # spectrogram: the training augmentations need the raw signal
            # to shift the event inside the window and to perturb it.
            window = _window_around(signal, centre, WINDOW_SAMPLES // 2)
            writers[split].add(
                window.astype(np.float16),
                label=EVENT_INDEX[label],
                clinical=[],
                meta={"file": name, "subject": subject, "event": label},
            )
            counts[split] += 1
            label_counts[label] += 1
            spans.append((new_start, new_end))

        # Background: the gaps between the annotated events. A background
        # window must lie **entirely** inside a gap - a window that overlaps
        # the edge of an event would teach the model that the event is
        # background, which destroys the precision of the event classes.
        spans.sort()
        gaps: List[Tuple[int, int]] = []
        cursor = 0
        for start, end in spans:
            if start - cursor > int(0.2 * SAMPLE_RATE):
                gaps.append((cursor, start))
            cursor = max(cursor, end)
        if signal.size - cursor > int(0.2 * SAMPLE_RATE):
            gaps.append((cursor, signal.size))

        half = WINDOW_SAMPLES // 2
        rng = np.random.default_rng(abs(hash(name)) % (2**32))
        for gap_start, gap_end in gaps:
            if gap_end - gap_start < WINDOW_SAMPLES:
                continue
            for _ in range(BACKGROUND_PER_RECORDING):
                centre = int(rng.integers(gap_start + half, gap_end - half))
                window = _window_around(signal, centre, half)
                writers[split].add(
                    window.astype(np.float16),
                    label=EVENT_INDEX["background"],
                    clinical=[],
                    meta={"file": name, "subject": subject, "event": "background"},
                )
                counts[split] += 1
                label_counts["background"] += 1

    for writer in writers.values():
        if writer.entries:
            writer.close()

    summary = {
        "source": "DPI-Watch: An Inhaler Sound Dataset (Zenodo 15221786)",
        "license": "CC BY 4.0",
        "citation": (
            "Shariat Panah D, Franciosi A, McCarthy C, Hines A. DPI-Watch: An "
            "Inhaler Sound Dataset. Zenodo; 2025. "
            "https://doi.org/10.5281/zenodo.15221786"
        ),
        "representation": (
            f"raw waveform, {SAMPLE_RATE} Hz, {WINDOW_SECONDS} s window; the "
            "log-mel spectrogram is computed during training"
        ),
        "event_names": EVENT_NAMES,
        "split": "by subject (subject-wise, no recording of a held-out subject in training)",
        "recordings_skipped": skipped,
        "label_counts": dict(label_counts),
        "splits": {
            split: {
                "samples": counts[split],
                "data": f"{split}_data.npy",
                "index": f"{split}_index.json",
            }
            for split in ("train", "val", "test")
        },
    }
    (out_dir / "events_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("event corpus: %s", summary["splits"])
    return summary


def build_technique_corpus(out_dir: Path) -> Dict:
    """The envelope/flow corpus from the inhaler audio + flow recordings."""
    if not FLOW_MAT.exists():
        raise FileNotFoundError(
            f"{FLOW_MAT} is missing - run scripts/acquire_data.py --dataset inhaler_flow first"
        )
    import scipy.io as sio

    payload = sio.loadmat(FLOW_MAT)
    key = next(k for k in payload if not k.startswith("__"))
    rows = payload[key]

    participants = sorted({int(np.ravel(row[0])[0]) for row in rows})
    writers = {
        split: MemmapWriter(out_dir / f"{split}_data.npy", dtype=np.float32)
        for split in ("train", "val", "test")
    }
    counts = defaultdict(int)
    errors: List[float] = []

    for row in rows:
        participant = int(np.ravel(row[0])[0])
        group = str(np.ravel(row[1])[0])
        flow = np.asarray(row[2], dtype=np.float64).ravel()
        envelope = np.asarray(row[3], dtype=np.float64).ravel()
        peak_flow = float(flow.max())
        if peak_flow <= 1.0:
            continue
        features = envelope_features(envelope)
        split = _participant_split(participant, participants)
        writers[split].add(
            features.astype(np.float32),
            label=0,
            clinical=[float(np.log(peak_flow))],
            meta={
                "participant": participant,
                "flow_group": group,
                "peak_flow_lpm": round(peak_flow, 2),
                "envelope_samples": int(envelope.size),
            },
        )
        counts[split] += 1
        errors.append(abs(peak_flow - float(np.exp(features[0]))))

    for writer in writers.values():
        if writer.entries:
            writer.close()

    summary = {
        "source": (
            "Data from: Estimation of inhalation flow profile using audio-based "
            "methods to assess inhaler medication adherence (Zenodo 5016951)"
        ),
        "license": "CC0 1.0",
        "citation": (
            "Taylor TE, Lacalle Muls H, Costello RW, Reilly RJ. Estimation of "
            "inhalation flow profile using audio-based methods to assess "
            "inhaler medication adherence. PLOS ONE 13(1):e0191330, 2018."
        ),
        "representation": "65 features: [log(envelope peak), normalised envelope shape x64]",
        "target": "log of the peak inspiratory flow in L/min",
        "split": "by participant (20 participants: 14 train / 3 val / 3 test)",
        "participants": len(participants),
        "label_counts": dict(counts),
        "splits": {
            split: {
                "samples": counts[split],
                "data": f"{split}_data.npy",
                "index": f"{split}_index.json",
            }
            for split in ("train", "val", "test")
        },
    }
    (out_dir / "technique_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("technique corpus: %s", summary["splits"])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the inhaler adherence corpora")
    parser.add_argument(
        "--out-dir", default=str(REPO_ROOT / "data/processed/adherence"), help="output directory"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    events = build_event_corpus(out_dir / "events")
    technique = build_technique_corpus(out_dir / "technique")

    summary = {
        "events": events,
        "technique": technique,
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("wrote %s", out_dir / "prep_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
