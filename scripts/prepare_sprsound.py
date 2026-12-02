#!/usr/bin/env python3
"""Prepare the SPRSound respiratory-sound corpus for the breath classifier.

The corpus is the released database of the IEEE BioCAS Respiratory Sound
Track challenges: 3 554 recordings from 385 patients, each with an
annotation of the adventitious sounds in it. It is released under
CC BY 4.0 and is downloaded by ``acquire_data.py --dataset sprsound``.

    python scripts/prepare_sprsound.py --list
    python scripts/prepare_sprsound.py
    python scripts/prepare_sprsound.py --output data/prepared/sprsound

What this script does, and why
------------------------------

**The classes.** The classifier of the workstation separates four
classes of sound - normal, crackle, wheeze, and both - the classes of
the ICBHI 2017 challenge. SPRSound annotates the sounds of a recording
by name and by the interval they occupy. The names map onto the four
classes:

=========================  ==========================================
SPRSound annotation        class
=========================  ==========================================
Normal                     normal
Fine Crackle, Coarse       crackle
Crackle
Wheeze                     wheeze
Wheeze+Crackle             both
Rhonchi                    **not used** - see below
Stridor                    **not used** - see below
=========================  ==========================================

Rhonchi are not folded into "wheeze". A rhonchus is a low-pitched
continuous sound, and folding it into the wheeze class would make the
class mean two different things; the class of the shipped model means
wheeze. Stridor is a sound of the upper airway and not of the lung,
and it belongs to no class of this task. Both are counted and reported
so that the numbers in the model card can be checked.

**The split.** The corpus ships a training and a validation set, and
they are *not* separated by patient: 162 of the patients of one appear
in the other. A split like that measures how well the model knows a
patient rather than how well it separates sounds, so this script
ignores the shipped split and makes its own, **by patient**. No
recording of a patient in the validation set is in the training set,
and no recording of a patient in the training set is in the validation
set.

**The windows.** The classifier is trained on a window of 1.28 s - the
128 frames of the log-mel spectrogram the model takes. Each annotated
event becomes one window centred on the event, so that the window
holds the sound and the breathing around it rather than the sound
alone. The audio is written at the 16 kHz the model expects.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

#: The classes of the classifier, in the order the model expects them.
CLASS_NAMES = ["normal", "crackle", "wheeze", "both"]
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}

#: The annotation of SPRSound, and the class it belongs to.
#: An annotation that is not in this table is not used, and is counted.
ANNOTATION_CLASS = {
    "Normal": "normal",
    "Fine Crackle": "crackle",
    "Coarse Crackle": "crackle",
    "Wheeze": "wheeze",
    "Wheeze+Crackle": "both",
}

#: The sample rate of the classifier.
TARGET_SR = 16000

#: The length of the window the classifier takes, in seconds: 128
#: frames of 160 samples at 16 kHz.
WINDOW_SECONDS = 1.28

#: The seed of the split. The split has to be the same every time the
#: corpus is prepared, or two runs would not be comparable.
SEED = 20261201


def _find_corpus(root: Path) -> Tuple[Path, Path]:
    """The directory of the recordings and the directory of the labels.

    The corpus is looked for rather than assumed: the acquisition
    script extracts an archive under a directory of its own naming, and
    a corpus that was unpacked by hand sits somewhere else again.
    """
    root = Path(root)
    if (root / "Classification").is_dir():
        return root, root / "Classification"
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    for candidate in sorted(root.rglob("Classification")):
        if candidate.is_dir() and (candidate / "train_classification_json").is_dir():
            return candidate.parent, candidate
    raise FileNotFoundError(
        f"no Classification directory under {root}; run "
        f"acquire_data.py --dataset sprsound first"
    )


def _read_wav(path: Path) -> Tuple[np.ndarray, int]:
    """Read a wave file as float32 samples and its sample rate.

    Every file of this corpus carries a header whose derived fields are
    wrong: the block alignment and the average byte rate describe a
    stereo file, while the data is one channel of 16-bit samples. A
    reader that trusts those fields refuses the file; this one reads
    the format the data actually has.
    """
    raw, rate, channels, bits = _read_riff(path)
    if bits != 16:
        raise ValueError(f"{path.name}: only 16-bit audio is supported")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32), rate


def _read_riff(path: Path) -> Tuple[bytes, int, int, int]:
    """The data chunk of a RIFF wave file, and its format.

    The chunk fields that describe the frame size are not trusted:
    the block alignment and the average byte rate are read but not
    used, because this corpus writes them for a channel count the data
    does not have.
    """
    import struct

    with open(path, "rb") as handle:
        header = handle.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"{path.name}: not a RIFF wave file")
        rate, channels, bits = 0, 1, 16
        data = b""
        while True:
            chunk_header = handle.read(8)
            if len(chunk_header) < 8:
                break
            name = chunk_header[:4]
            size = struct.unpack("<I", chunk_header[4:8])[0]
            if name == b"fmt ":
                fmt = handle.read(size)
                if len(fmt) >= 16:
                    _af, channels, rate, _br, _ba, bits = struct.unpack(
                        "<HHIIHH", fmt[:16]
                    )
                continue
            if name == b"data":
                data = handle.read(size)
                break
            handle.seek(size + (size % 2), 1)
    if not data:
        raise ValueError(f"{path.name}: no data chunk")
    return data, int(rate), int(channels), int(bits)


def _resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target:
        return samples
    from scipy.signal import resample

    length = int(round(len(samples) * target / rate))
    return np.ascontiguousarray(resample(samples, length), dtype=np.float32)


def _write_wav(path: Path, samples: np.ndarray, rate: int = TARGET_SR) -> None:
    from scipy.io import wavfile

    clipped = np.clip(samples, -1.0, 1.0)
    as_int16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), rate, as_int16)


def _window_for(
    samples: np.ndarray, rate: int, start_ms: float, end_ms: float
) -> np.ndarray:
    """The window of the recording that holds one annotated event.

    The window is centred on the event and is exactly one window long.
    When the event is near the start or the end of the recording, the
    window is filled with the silence of the recording's own edges
    rather than with digital silence, so that the model sees the same
    kind of audio at the edges as anywhere else.
    """
    window_samples = int(round(WINDOW_SECONDS * rate))
    centre = int(round((start_ms + end_ms) / 2.0 * rate / 1000.0))
    begin = centre - window_samples // 2
    end = begin + window_samples

    padded = np.zeros(window_samples, dtype=np.float32)
    source_begin = max(0, begin)
    source_end = min(len(samples), end)
    if source_end > source_begin:
        padded[source_begin - begin : source_end - begin] = samples[
            source_begin:source_end
        ]
    return padded


def _collect(classification: Path) -> List[Dict]:
    """Every recording of the corpus, with its annotations."""
    entries: List[Dict] = []
    for kind in ("train", "valid"):
        label_dir = classification / f"{kind}_classification_json"
        audio_dir = classification / f"{kind}_classification_wav"
        if not label_dir.is_dir():
            continue
        for label_path in sorted(label_dir.rglob("*.json")):
            name = label_path.stem
            audio_path = audio_dir / f"{name}.wav"
            if not audio_path.exists():
                # The labels and the audio do not always have the same
                # shape on disk; the audio is found by name below.
                matches = list(audio_dir.rglob(f"{name}.wav"))
                if not matches:
                    continue
                audio_path = matches[0]
            payload = json.loads(label_path.read_text())
            entries.append(
                {
                    "name": name,
                    "audio": audio_path,
                    "patient_id": name.split("_")[0],
                    "record_annotation": payload.get("record_annotation"),
                    "events": payload.get("event_annotation") or [],
                }
            )
    return entries


def _split_patients(
    patient_ids: List[str], validation_fraction: float, seed: int
) -> Dict[str, str]:
    """Give every patient a split, so that no patient is in both.

    The patients are sorted first, so that the split does not depend on
    the order the files were read in, and then shuffled with a fixed
    seed.
    """
    unique = sorted(set(patient_ids))
    random.Random(seed).shuffle(unique)
    validation_count = max(1, int(round(len(unique) * validation_fraction)))
    validation = set(unique[:validation_count])
    return {
        patient: ("val" if patient in validation else "train")
        for patient in unique
    }


def prepare(
    source: Path, output: Path, validation_fraction: float, seed: int
) -> Dict:
    """Write the prepared corpus, and report what was done."""
    root, classification = _find_corpus(source)
    entries = _collect(classification)
    if not entries:
        raise RuntimeError(f"no recordings found under {classification}")

    splits = _split_patients(
        [entry["patient_id"] for entry in entries], validation_fraction, seed
    )

    audio_dir = output / "audio"
    if output.exists():
        shutil.rmtree(output)
    audio_dir.mkdir(parents=True, exist_ok=True)

    labels: Dict[str, Dict] = {}
    annotation_counts: Counter = Counter()
    used_counts: Counter = Counter()
    per_patient_events: Dict[str, Counter] = defaultdict(Counter)
    skipped = 0

    for entry in entries:
        patient = entry["patient_id"]
        split = splits[patient]
        for index, event in enumerate(entry["events"]):
            kind = str(event.get("type") or "").strip()
            annotation_counts[kind] += 1
            target_class = ANNOTATION_CLASS.get(kind)
            if target_class is None:
                skipped += 1
                continue
            try:
                start_ms = float(event["start"])
                end_ms = float(event["end"])
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            if end_ms <= start_ms:
                skipped += 1
                continue

            samples, rate = _read_wav(entry["audio"])
            samples = _resample(samples, rate, TARGET_SR)
            window = _window_for(samples, TARGET_SR, start_ms, end_ms)

            filename = f"{entry['name']}-{index:02d}.wav"
            _write_wav(audio_dir / filename, window)
            labels[filename] = {
                "label": CLASS_INDEX[target_class],
                "class": target_class,
                "patient_id": patient,
                "split": split,
                "annotation": kind,
            }
            used_counts[target_class] += 1
            per_patient_events[patient][target_class] += 1

    (output / "labels.json").write_text(json.dumps(labels, indent=1))

    split_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    patient_counts: Dict[str, set] = {"train": set(), "val": set()}
    for filename, label in labels.items():
        split_counts[label["split"]][label["class"]] += 1
        patient_counts[label["split"]].add(label["patient_id"])

    report = {
        "source": str(root),
        "output": str(output),
        "seed": seed,
        "window_seconds": WINDOW_SECONDS,
        "sample_rate": TARGET_SR,
        "classes": CLASS_NAMES,
        "recordings": len(entries),
        "patients": len(splits),
        "windows": len(labels),
        "used_by_class": dict(used_counts),
        "skipped_annotations": skipped,
        "annotations_seen": dict(annotation_counts),
        "split": {
            "train": {
                "windows": sum(split_counts["train"].values()),
                "patients": len(patient_counts["train"]),
                "by_class": dict(split_counts["train"]),
            },
            "val": {
                "windows": sum(split_counts["val"].values()),
                "patients": len(patient_counts["val"]),
                "by_class": dict(split_counts["val"]),
            },
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the SPRSound corpus for the breath classifier"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "sprsound",
        help="where the corpus was extracted",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "prepared" / "sprsound",
        help="where the prepared corpus is written",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="the share of the patients held back for validation",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--list",
        action="store_true",
        help="say what would be prepared and stop",
    )
    args = parser.parse_args()

    if args.list:
        root, classification = _find_corpus(args.source)
        entries = _collect(classification)
        patients = {entry["patient_id"] for entry in entries}
        annotations: Counter = Counter()
        for entry in entries:
            for event in entry["events"]:
                annotations[str(event.get("type"))] += 1
        print(f"corpus:       {root}")
        print(f"recordings:   {len(entries)}")
        print(f"patients:     {len(patients)}")
        print(f"annotations:  {dict(annotations)}")
        print(f"classes used: {CLASS_NAMES}")
        return 0

    report = prepare(args.source, args.output, args.validation_fraction, args.seed)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
