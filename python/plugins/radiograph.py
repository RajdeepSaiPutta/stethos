"""Reading a radiograph for the viewer.

This module **reads** a radiograph and nothing else.  No model runs
here, nothing is inferred and no finding is produced, so the viewer may
be used in a clinical workstation and the viewer is not a medical
device.  Every number this module returns describes the file or the
pixels of the file, and each one is named.

Two things are kept apart on purpose.

* The **window** of a DICOM image is a pair of numbers in the header:
  the centre and the width.  Applying it is arithmetic that the reader
  can check line by line, and it is what makes a chest film readable.
  The viewer offers it and lets the reader move it.
* The **3-D view** in the front end is not a reconstruction.  A single
  radiograph is a projection of the chest onto a plane, and the depth
  of the body is not in the file: the volume the viewer renders is the
  projection extruded with a small variation, and it is a picture of
  the pixels rather than an anatomy.

The module therefore never produces a clinical value.  The findings of
the chest X-ray models live in :mod:`plugins.cxr`, they were trained on
synthetic radiographs, and they are behind the research switch.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["read_radiograph", "RADIOGRAPH_SUFFIXES"]


#: The files the viewer reads.
RADIOGRAPH_SUFFIXES = (
    ".dcm",
    ".dicom",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
)

#: The DICOM header fields the viewer shows.
#:
#: The list is short and fixed on purpose.  The header of a radiograph
#: carries the name and the number of the patient, and the workstation
#: keeps its patients in a registry of its own: a second copy of the
#: identifier, read from a file that may belong to another study, is a
#: way to mix two patients up.  The session's patient is the one in
#: context.
DICOM_FIELDS = (
    ("Modality", "modality"),
    ("StudyDate", "study_date"),
    ("StudyDescription", "study_description"),
    ("SeriesDescription", "series_description"),
    ("Manufacturer", "manufacturer"),
    ("InstitutionName", "institution"),
    ("Rows", "rows"),
    ("Columns", "columns"),
    ("BitsAllocated", "bits_allocated"),
    ("PhotometricInterpretation", "photometric_interpretation"),
    ("PatientPosition", "patient_position"),
    ("KVP", "kvp"),
    ("Exposure", "exposure"),
)


def _first_number(value: Any) -> Optional[float]:
    """The first number of a DICOM value.

    ``WindowCenter`` and ``WindowWidth`` may carry one number or a list
    of them, one per VOI window.  The first is the one a viewer shows.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _apply_window(arr: np.ndarray, center: float, width: float) -> np.ndarray:
    """Map the pixels through a window and return them in 0..1.

    The window is the pair of numbers of the DICOM standard: the
    ``center`` is the value that is mapped to the middle of the grey
    scale and the ``width`` is the span of values that the whole grey
    scale covers.  Everything below the lower bound is black and
    everything above the upper bound is white.
    """
    if width <= 0:
        width = 1.0
    lower = center - width / 2.0
    upper = center + width / 2.0
    mapped = (arr - lower) / (upper - lower)
    return np.clip(mapped, 0.0, 1.0)


def _dicom_window(ds: Any, arr: np.ndarray) -> Tuple[float, float, str]:
    """The window of a DICOM image and where it came from.

    The header of the image says which window the image was acquired
    with, and that is the window a reader expects to see first.  When
    the header carries none, the whole range of the pixels is used and
    the panel says so.
    """
    center = _first_number(getattr(ds, "WindowCenter", None))
    width = _first_number(getattr(ds, "WindowWidth", None))
    if center is not None and width is not None and width > 0:
        return center, width, "the DICOM header"

    # A VOI LUT sequence carries a table of mappings rather than a pair
    # of numbers.  pydicom knows how to apply it.
    if getattr(ds, "VOILUTSequence", None):
        try:
            from pydicom.pixels import apply_voi_lut

            applied = np.asarray(apply_voi_lut(arr, ds))
            low = float(np.min(applied))
            high = float(np.max(applied))
            if high > low:
                return (low + high) / 2.0, high - low, "the VOI LUT of the image"
        except Exception as error:  # pragma: no cover - depends on pydicom
            logger.warning("the VOI LUT of the image could not be applied: %s", error)

    low = float(np.min(arr))
    high = float(np.max(arr))
    if high <= low:
        # A flat image has no range to window.  The window is one unit
        # wide at the value of the image, and the panel says the image
        # has no range rather than showing a division by zero.
        return low, 1.0, "the image has no range"
    return (low + high) / 2.0, high - low, "the full range of the pixels"


def _read_dicom(data: bytes) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Read a DICOM image.

    Returns the pixels in the units of the image, the window of the
    header and the header fields the viewer shows.
    """
    import pydicom

    try:
        dataset = pydicom.dcmread(io.BytesIO(data))
    except Exception as error:
        raise ValueError(f"the file is not a DICOM image: {error}") from error

    try:
        pixels = dataset.pixel_array
    except Exception as error:
        raise ValueError(
            "the pixels of the DICOM image could not be read: "
            f"{error}. A compressed transfer syntax needs a decoder that "
            "this build does not carry."
        ) from error

    arr = np.asarray(pixels, dtype=np.float64)

    slope = _first_number(getattr(dataset, "RescaleSlope", None))
    intercept = _first_number(getattr(dataset, "RescaleIntercept", None))
    if slope is not None:
        arr = arr * slope
    if intercept is not None:
        arr = arr + intercept

    center, width, window_source = _dicom_window(dataset, arr)

    metadata: Dict[str, Any] = {}
    for tag, name in DICOM_FIELDS:
        value = getattr(dataset, tag, None)
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        metadata[name] = text

    return arr, {"center": center, "width": width, "source": window_source}, metadata


def _read_image(data: bytes) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Read a PNG, a JPEG or a TIFF.

    Returns the pixels, the window of the whole range and no header.
    """
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("the file could not be read as an image")

    if image.ndim == 3:
        # A colour picture of a radiograph is unusual, and the viewer
        # shows the luminance of it.  The channels are averaged with the
        # weights of the standard, so the grey of the picture does not
        # change.
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    arr = np.asarray(image, dtype=np.float64)

    low = float(np.min(arr))
    high = float(np.max(arr))
    if high <= low:
        center, width, source = low, 1.0, "the image has no range"
    else:
        center, width, source = (low + high) / 2.0, high - low, "the full range of the pixels"

    return arr, {"center": center, "width": width, "source": source}, {}


def _looks_like_dicom(data: bytes, name: str) -> bool:
    """Is this a DICOM image?

    The standard puts the marker ``DICM`` at the 128th byte of the
    file.  A file that was written without the preamble has none, and
    the name of the file is the other hint.
    """
    if len(data) >= 132 and data[128:132] == b"DICM":
        return True
    suffix = Path(name).suffix.lower()
    return suffix in (".dcm", ".dicom")


def read_radiograph(
    path: str = "",
    data: Optional[bytes] = None,
    name: str = "",
    window: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Read a radiograph and return it as a picture the viewer can show.

    The file is given either as a path on this machine or as the bytes
    of the file.  The ``window`` argument is the pair of numbers the
    reader chose: when it is absent the window of the DICOM header is
    used, and when the file is not a DICOM the whole range of its
    pixels is.

    The answer carries the window that was applied and where it came
    from, so the panel never shows a picture without saying how it was
    made.
    """
    if data is None:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"there is no file at {file_path}")
        data = file_path.read_bytes()
        name = name or file_path.name
    if not name:
        name = "the file"

    if _looks_like_dicom(data, name):
        arr, applied, metadata = _read_dicom(data)
        source = "dicom"
    else:
        suffix = Path(name).suffix.lower()
        if suffix and suffix not in RADIOGRAPH_SUFFIXES:
            raise ValueError(
                f"{suffix} is not a radiograph the viewer reads. "
                "The viewer reads DICOM, PNG, JPEG, TIFF and BMP."
            )
        arr, applied, metadata = _read_image(data)
        source = "image"

    if window is not None:
        # The reader moved the window.  The window of the header is not
        # the window on the screen any more, and the panel says which
        # one it is.
        center = _first_number(window.get("center"))
        width = _first_number(window.get("width"))
        if center is not None and width is not None and width > 0:
            applied = {"center": center, "width": width, "source": "the reader's window"}

    mapped = _apply_window(arr, applied["center"], applied["width"])

    photometric = str(metadata.get("photometric_interpretation", "") or "")
    if photometric.strip().upper() == "MONOCHROME1":
        # MONOCHROME1 is the rare convention in which the brightest
        # value is the air around the patient and the darkest one is
        # the tissue.  The viewer shows the film the way a reader
        # expects to see it, which is the other way round.
        mapped = 1.0 - mapped

    height, width_px = mapped.shape[:2]
    encoded = (np.clip(mapped, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ok, buffer = cv2.imencode(".png", encoded)
    if not ok:
        raise ValueError("the image could not be encoded")

    return {
        "image": "data:image/png;base64," + base64.b64encode(buffer).decode("ascii"),
        "width": int(width_px),
        "height": int(height),
        "source": source,
        "window": {"center": float(applied["center"]), "width": float(applied["width"])},
        "window_source": str(applied["source"]),
        "pixel_range": {"minimum": float(np.min(arr)), "maximum": float(np.max(arr))},
        "metadata": metadata,
        "note": (
            "This is the pixels of the file, windowed for the screen. "
            "Nothing was inferred from them: the chest X-ray models that "
            "would read the film are in the research panel, and they were "
            "trained on synthetic radiographs."
        ),
    }
