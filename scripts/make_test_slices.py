#!/usr/bin/env python3
"""Cut the **real slices** of the corpora that the repository ships.

The gate of the project has to be able to run on a machine that holds
**no corpora**: the corpora are 125 GB of DICOM, EDF, TIFF and WAV that
are downloaded and prepared on the machine that trains the models. A
test that needs a corpus can only be run there — and a test that can
only be run there is a test that protects nothing on the machine that
ships the product.

So the repository ships the smallest real slice that each of those
tests needs:

* one labelled CT slice of the Copenhagen emphysema corpus,
* two hours of one PSG recording of the Sleep-EDF corpus,
* one patient of the TCIA NSCLC-Radiomics cohort - the planning CT and
  the radiotherapy structure set.

Everything here is **real**: the bytes come from the corpus, they are
not generated. The point of a slice is to keep the *reader* honest -
a DICOM series, an EDF header, a TIFF of a lung - and not to train
anything.

    python scripts/acquire_data.py --dataset emphysema_db
    python scripts/acquire_data.py --dataset sleep_edfx --limit 1
    python scripts/acquire_nsclc.py --patients 1
    python scripts/make_test_slices.py

The script writes into ``test-data/`` and prints what it wrote.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "raw"
TEST_DATA = REPO_ROOT / "test-data"

#: The channels the sleep model reads, and the two hours of the night
#: that are enough for a whole-night test (240 epochs of 30 seconds).
SLEEP_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
SLEEP_HOURS = 2

EMPHYSEMA_SLICE = "slices/subject10_bottom.tiff"


def _report(path: Path, source: str) -> None:
    size = path.stat().st_size if path.exists() else 0
    print(f"  wrote {path.relative_to(REPO_ROOT)} ({size / 1e6:.2f} MB) from {source}")


def cut_emphysema() -> bool:
    """One labelled slice of the Copenhagen emphysema corpus."""
    archive = DATA_ROOT / "emphysema_db" / "slices.zip"
    if not archive.exists():
        print("  the emphysema corpus is not on the machine - skipped")
        return False

    target_dir = TEST_DATA / "ct" / "emphysema"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(EMPHYSEMA_SLICE).name

    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        source = next((name for name in names if name.endswith(EMPHYSEMA_SLICE)), None)
        if source is None:
            source = next(
                (name for name in names if name.endswith("subject10_bottom.tiff")), None
            )
        if source is None:
            print("  the archive holds no subject10_bottom.tiff - skipped")
            return False
        target.write_bytes(bundle.read(source))

    _report(target, archive.name)
    return True


def cut_sleep() -> bool:
    """Two hours of one PSG recording of the Sleep-EDF corpus."""
    source = DATA_ROOT / "sleep_edfx" / "SC4001E0-PSG.edf"
    if not source.exists() or source.stat().st_size == 0:
        print("  the Sleep-EDF recording is not on the machine - skipped")
        return False

    import numpy as np
    import pyedflib

    target_dir = TEST_DATA / "sleep"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"SC4001E0-PSG-{SLEEP_HOURS}h.edf"

    reader = pyedflib.EdfReader(str(source))
    try:
        labels = reader.getSignalLabels()
        signals = []
        frequencies = []
        physical_min = []
        physical_max = []
        for wanted in SLEEP_CHANNELS:
            index = next(
                (
                    i
                    for i, label in enumerate(labels)
                    if label.strip().lower() == wanted.strip().lower()
                ),
                None,
            )
            if index is None:
                print(f"  the recording has no channel {wanted!r} - skipped")
                return False
            samples = reader.readSignal(index).astype(np.float64)
            rate = int(reader.getSampleFrequency(index))
            keep = rate * 3600 * SLEEP_HOURS
            signals.append(samples[:keep])
            frequencies.append(rate)
            physical_min.append(float(reader.getPhysicalMinimum(index)))
            physical_max.append(float(reader.getPhysicalMaximum(index)))
    finally:
        reader.close()

    writer = pyedflib.EdfWriter(str(target), len(signals), file_type=1)
    try:
        for index, (label, signal) in enumerate(zip(SLEEP_CHANNELS, signals)):
            writer.setSignalHeader(
                index,
                {
                    "label": label,
                    "dimension": "uV",
                    "physical_min": physical_min[index],
                    "physical_max": physical_max[index],
                    "digital_min": -32768,
                    "digital_max": 32767,
                    "sample_frequency": frequencies[index],
                },
            )
        writer.writeSamples([signal.astype(np.float32) for signal in signals])
    finally:
        writer.close()

    _report(target, source.name)
    return True


def cut_nsclc() -> bool:
    """One patient of the TCIA NSCLC-Radiomics cohort."""
    source_dir = DATA_ROOT / "nsclc_radiomics" / "LUNG1-001"
    if not source_dir.exists():
        print("  the NSCLC cohort is not on the machine - skipped")
        return False

    target_dir = TEST_DATA / "ct" / "nsclc" / "LUNG1-001"
    target_dir.mkdir(parents=True, exist_ok=True)
    written = False
    for name in ("ct.zip", "rtstruct.zip"):
        source = source_dir / name
        if not source.exists():
            continue
        target = target_dir / name
        shutil.copy2(source, target)
        _report(target, str(source.relative_to(REPO_ROOT)))
        written = True
    if not written:
        print("  the patient holds no archives - skipped")
    return written


def cut_ct_volume() -> bool:
    """A real chest CT as a NIfTI, for the CT quantitative model.

    The CT quantitative model takes a NIfTI volume, and the archive it
    was trained on (TotalSegmentator) is 53 GB. The patient of the
    NSCLC cohort is a **real** chest CT that is already on the machine,
    so the volume is cut out of it: thirty-two slices of the thorax,
    cropped to the chest with a margin of twenty millimetres around the
    lung.

    The margin is not decoration: the model only reports a lung it can
    see inside the patient, and the patient is found by filling the
    holes of the chest wall in every axial slice. A crop that cuts the
    chest wall leaves the lung outside the patient, and the model
    refuses - which is the right answer for a cropped scan, but not
    what this slice is for.

    The crop is a crop and not a fabrication: the attenuation values
    are the values of the scan, and the voxel size travels in the NIfTI
    header.
    """
    source = DATA_ROOT / "nsclc_radiomics" / "LUNG1-001" / "ct.zip"
    if not source.exists():
        print("  the NSCLC CT is not on the machine - skipped")
        return False

    import numpy as np

    sys.path.insert(0, str(REPO_ROOT / "python"))
    from plugins.ct_quant.plugin import _patient_envelope
    from plugins.prognostication.features import read_ct_zip

    volume = read_ct_zip(source)
    hu = volume.hu

    # The lung: the air **inside** the patient. The air outside the body
    # is -1000 HU as well.
    envelope = _patient_envelope(hu)
    lung = (hu < -400.0) & envelope
    per_slice = lung.reshape(hu.shape[0], -1).sum(axis=1)
    slices = np.flatnonzero(per_slice > 5000)
    if slices.size == 0:
        print("  the scan holds no lung - skipped")
        return False
    middle = int(slices[len(slices) // 2])

    # The chest: the bounding box of the lung on the middle slice, with
    # twenty millimetres of chest wall around it.
    ys, xs = np.nonzero(lung[middle].any(axis=1)), np.nonzero(lung[middle].any(axis=0))
    if ys[0].size == 0:
        print("  the scan holds no lung on the middle slice - skipped")
        return False
    margin = int(round(20.0 / volume.spacing[1]))
    y0 = max(0, int(ys[0].min()) - margin)
    y1 = min(hu.shape[1], int(ys[0].max()) + margin)
    x0 = max(0, int(xs[0].min()) - margin)
    x1 = min(hu.shape[2], int(xs[0].max()) + margin)
    z0 = max(0, middle - 16)
    z1 = min(hu.shape[0], z0 + 32)

    cropped = hu[z0:z1, y0:y1, x0:x1]

    target_dir = TEST_DATA / "ct" / "nsclc"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "LUNG1-001-chest.nii.gz"

    import nibabel as nib

    # A NIfTI file holds the volume as (x, y, z): the first axis is
    # left-right, the last one is the slice axis. The CT was read from
    # DICOM as (z, y, x), so it is transposed on the way out - and the
    # affine says which way is up, so that every tool that reads the
    # file knows the anatomy.
    volume_xzy = np.transpose(cropped, (2, 1, 0))
    affine = np.array(
        [
            [0.0, 0.0, float(volume.spacing[2]), 0.0],
            [0.0, float(volume.spacing[1]), 0.0, 0.0],
            [float(volume.spacing[0]), 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    image = nib.Nifti1Image(volume_xzy.astype(np.int16), affine)
    image.header.set_zooms(
        (float(volume.spacing[2]), float(volume.spacing[1]), float(volume.spacing[0]))
    )
    nib.save(image, str(target))

    _report(target, f"{source.name} ({cropped.shape}, {volume.spacing} mm)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=["emphysema", "sleep", "nsclc", "ct-volume"],
        help="cut only one of the slices",
    )
    args = parser.parse_args()

    jobs = {
        "emphysema": cut_emphysema,
        "sleep": cut_sleep,
        "nsclc": cut_nsclc,
        "ct-volume": cut_ct_volume,
    }

    print("the real slices of the corpora:")
    for name, job in jobs.items():
        if args.only and args.only != name:
            continue
        print(f" {name}:")
        job()
    return 0


if __name__ == "__main__":
    sys.exit(main())
