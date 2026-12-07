"""Make a couple of radiographs to look at in the viewer.

The pictures are made here and not taken from anywhere: a chest drawn
with the shapes of a chest (two lung fields, a heart between them, a
trachea above it and a spine down the middle) on a 12-bit grey scale,
so that the window of the DICOM has something to work with.

    python3 scripts/make_test_radiographs.py /tmp/opencode/films
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SIZE = 768


def _chest() -> np.ndarray:
    """A drawn chest: two lung fields, a heart, a trachea and a spine."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    cx, cy = SIZE / 2.0, SIZE / 2.0

    # the body: a soft bright oval
    body = (((xx - cx) / (SIZE * 0.36)) ** 2 + ((yy - cy * 0.98) / (SIZE * 0.46)) ** 2) < 1.0
    image = np.full((SIZE, SIZE), 320.0)
    image[body] = 1500.0

    # the lungs: two dark fields
    for offset in (-0.135, 0.135):
        lung = (((xx - cx - SIZE * offset) / (SIZE * 0.135)) ** 2 + ((yy - cy) / (SIZE * 0.29)) ** 2) < 1.0
        image[lung] = 520.0

    # the heart: a bright oval on the left of the chest
    heart = (((xx - cx - SIZE * 0.075) / (SIZE * 0.115)) ** 2 + ((yy - cy + SIZE * 0.10) / (SIZE * 0.135)) ** 2) < 1.0
    image[heart] = 2450.0

    # the trachea: a bright column above the heart
    trachea = (np.abs(xx - cx) < SIZE * 0.022) & (yy < cy - SIZE * 0.22)
    image[trachea] = 3000.0

    # the spine: a bright column down the middle
    spine = (np.abs(xx - cx) < SIZE * 0.028) & (yy > cy - SIZE * 0.18)
    image[spine] = 2850.0

    # the ribs: arcs across the lung fields
    for row in range(6):
        offset = SIZE * (0.16 + row * 0.052)
        arc = (np.abs(((yy - (cy - offset)) / (SIZE * 0.33)) ** 2 + ((xx - cx) / (SIZE * 0.30)) ** 2 - 1.0) < 0.02)
        arc = arc & (yy > cy - offset)
        image[arc & body] = 2750.0

    # the skin edge and the noise of a real exposure
    edge = body & ~(
        (((xx - cx) / (SIZE * 0.36)) ** 2 + ((yy - cy * 0.98) / (SIZE * 0.46)) ** 2) < 0.94
    )
    image[edge] = 2150.0
    image += np.random.default_rng(7).normal(0, 40, image.shape)
    return np.clip(image, 0, 4095).astype(np.uint16)


def write_dicom(path: Path, pixels: np.ndarray) -> None:
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.Rows = pixels.shape[0]
    dataset.Columns = pixels.shape[1]
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 12
    dataset.HighBit = 11
    dataset.PixelRepresentation = 0
    dataset.WindowCenter = 1500
    dataset.WindowWidth = 2500
    dataset.Modality = "CR"
    dataset.Manufacturer = "Stethos test bench"
    dataset.InstitutionName = "Stethos"
    dataset.StudyDescription = "CHEST (ONE VIEW)"
    dataset.SeriesDescription = "PA chest"
    dataset.PatientPosition = "PA"
    dataset.StudyDate = "20261206"
    dataset.KVP = 120
    dataset.PixelData = pixels.tobytes()
    dataset.save_as(str(path), enforce_file_format=True)


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/films")
    folder.mkdir(parents=True, exist_ok=True)
    pixels = _chest()
    write_dicom(folder / "chest.dcm", pixels)

    import cv2

    cv2.imwrite(str(folder / "chest.png"), (pixels / 4095.0 * 255).astype(np.uint8))
    print(f"wrote {folder / 'chest.dcm'}")
    print(f"wrote {folder / 'chest.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
