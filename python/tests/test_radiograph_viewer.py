"""Tests for the radiograph viewer.

The viewer shows the pixels of a radiograph.  It runs no model, so the
rule of this file is simple: **nothing in the answer was inferred from
the image**, and every number in the answer describes the file or its
pixels.

The window is the pair of numbers of the DICOM standard, and the
reader may move it.  These tests check the arithmetic of the window
against the pixels of a file that is built here, so the expected values
are known exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.radiograph import read_radiograph  # noqa: E402


def _write_dicom(path: Path, pixels: np.ndarray, **header) -> Path:
    """Write a DICOM image with known pixels."""
    import pydicom
    from pydicom.dataset import Dataset, FileDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.Rows = int(pixels.shape[0])
    dataset.Columns = int(pixels.shape[1])
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelData = pixels.astype(np.uint16).tobytes()
    for key, value in header.items():
        setattr(dataset, key, value)
    dataset.save_as(str(path), enforce_file_format=True)
    return path


def test_a_dicom_is_read_and_windowed(tmp_path):
    """The header's window is applied to the pixels."""
    pixels = np.zeros((8, 8), dtype=np.uint16)
    pixels[2:6, 2:6] = 2000
    path = _write_dicom(
        tmp_path / "film.dcm",
        pixels,
        WindowCenter=1000,
        WindowWidth=2000,
        Modality="CR",
    )

    answer = read_radiograph(str(path))

    assert answer["source"] == "dicom"
    assert answer["width"] == 8
    assert answer["height"] == 8
    assert answer["window"] == {"center": 1000.0, "width": 2000.0}
    assert answer["window_source"] == "the DICOM header"
    assert answer["metadata"]["modality"] == "CR"


def test_the_window_maps_the_pixels_exactly(tmp_path):
    """The arithmetic of the window is the arithmetic of the standard.

    With a centre of 1000 and a width of 2000, the lower bound is 0 and
    the upper bound is 2000: a pixel of 1000 is the middle of the grey
    scale, a pixel of 0 is black and a pixel of 2000 is white.
    """
    pixels = np.array([[0, 500], [1000, 2000]], dtype=np.uint16)
    path = _write_dicom(
        tmp_path / "film.dcm",
        pixels,
        WindowCenter=1000,
        WindowWidth=2000,
    )

    answer = read_radiograph(str(path))

    import base64
    import cv2

    raw = base64.b64decode(answer["image"].split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert decoded.shape == (2, 2)
    assert int(decoded[0, 0]) == 0
    assert int(decoded[0, 1]) == round(500 / 2000 * 255)
    assert int(decoded[1, 0]) == round(1000 / 2000 * 255)
    assert int(decoded[1, 1]) == 255


def test_the_readers_window_wins_over_the_header(tmp_path):
    """When the reader moves the window, the answer says so."""
    pixels = np.array([[0, 2000]], dtype=np.uint16)
    path = _write_dicom(
        tmp_path / "film.dcm",
        pixels,
        WindowCenter=1000,
        WindowWidth=2000,
    )

    answer = read_radiograph(str(path), window={"center": 1000, "width": 400})

    assert answer["window"] == {"center": 1000.0, "width": 400.0}
    assert answer["window_source"] == "the reader's window"


def test_a_file_without_a_window_uses_the_full_range(tmp_path):
    """A DICOM without a window in the header is shown in full."""
    pixels = np.array([[10, 90]], dtype=np.uint16)
    path = _write_dicom(tmp_path / "film.dcm", pixels)

    answer = read_radiograph(str(path))

    assert answer["window"]["center"] == 50.0
    assert answer["window"]["width"] == 80.0
    assert answer["window_source"] == "the full range of the pixels"


def test_a_monochrome1_image_is_shown_the_way_a_reader_expects(tmp_path):
    """MONOCHROME1 is inverted on the screen.

    In that convention the brightest value is the air around the
    patient.  The viewer shows the film the way a reader expects to
    see it, which is the other way round.
    """
    pixels = np.array([[0, 4095]], dtype=np.uint16)
    path = _write_dicom(
        tmp_path / "film.dcm",
        pixels,
        PhotometricInterpretation="MONOCHROME1",
        WindowCenter=2047,
        WindowWidth=4096,
    )

    answer = read_radiograph(str(path))

    import base64
    import cv2

    raw = base64.b64decode(answer["image"].split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert int(decoded[0, 0]) == 255
    assert int(decoded[0, 1]) == 0


def test_a_png_is_read(tmp_path):
    """A picture of a radiograph is read like any other file."""
    import cv2

    picture = np.full((16, 16), 128, dtype=np.uint8)
    path = tmp_path / "film.png"
    cv2.imwrite(str(path), picture)

    answer = read_radiograph(str(path))

    assert answer["source"] == "image"
    assert answer["width"] == 16
    assert answer["height"] == 16
    assert answer["image"].startswith("data:image/png;base64,")


def test_the_answer_says_that_nothing_was_inferred():
    """The answer carries the sentence that says what it is."""
    import cv2
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "film.png"
        cv2.imwrite(str(path), np.zeros((4, 4), dtype=np.uint8))
        answer = read_radiograph(str(path))

    assert "Nothing was inferred" in answer["note"]
    assert "synthetic" in answer["note"]


def test_a_file_that_is_not_a_radiograph_is_refused(tmp_path):
    """A file the viewer cannot read is refused with a reason."""
    path = tmp_path / "notes.txt"
    path.write_text("not an image")

    with pytest.raises(ValueError) as error:
        read_radiograph(str(path))
    assert "not a radiograph" in str(error.value)


def test_a_file_that_is_not_there_is_refused(tmp_path):
    """A path that holds nothing is refused, not read as empty."""
    with pytest.raises(FileNotFoundError):
        read_radiograph(str(tmp_path / "missing.dcm"))


def test_the_bytes_of_a_file_are_read_too(tmp_path):
    """A caller that holds the file and not a path to it is served too."""
    import cv2

    path = tmp_path / "film.png"
    cv2.imwrite(str(path), np.full((8, 8), 100, dtype=np.uint8))

    answer = read_radiograph(data=path.read_bytes(), name="film.png")

    assert answer["width"] == 8
    assert answer["height"] == 8
    assert answer["source"] == "image"


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(tmp_path):
    """A client of the sidecar."""
    from fastapi.testclient import TestClient

    from api.database import Database, set_database
    from api.main import app

    store = Database(tmp_path / "records.db")
    store.migrate()
    set_database(store)
    yield TestClient(app)
    set_database(None)


def test_the_route_reads_a_radiograph(client, tmp_path):
    """The route returns the picture of the file."""
    import cv2

    path = tmp_path / "film.png"
    cv2.imwrite(str(path), np.full((8, 8), 100, dtype=np.uint8))

    answer = client.post("/image/radiograph", json={"input_path": str(path)})

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["source"] == "image"
    assert body["width"] == 8
    assert body["height"] == 8
    assert body["image"].startswith("data:image/png;base64,")


def test_the_route_takes_the_window_of_the_reader(client, tmp_path):
    """The window of the reader travels with the request."""
    import cv2

    path = tmp_path / "film.png"
    cv2.imwrite(str(path), np.array([[0, 255]], dtype=np.uint8))

    answer = client.post(
        "/image/radiograph",
        json={"input_path": str(path), "window": {"center": 128, "width": 64}},
    )

    assert answer.status_code == 200, answer.text
    assert answer.json()["window"] == {"center": 128.0, "width": 64.0}
    assert answer.json()["window_source"] == "the reader's window"


def test_the_route_refuses_a_file_it_cannot_read(client, tmp_path):
    """A file the viewer cannot read is refused with a reason."""
    path = tmp_path / "notes.txt"
    path.write_text("not an image")

    answer = client.post("/image/radiograph", json={"input_path": str(path)})

    assert answer.status_code == 400
    assert "not a radiograph" in answer.json()["detail"]


def test_the_route_refuses_a_path_that_holds_nothing(client, tmp_path):
    """A path that holds nothing is a 404, not an empty picture."""
    answer = client.post(
        "/image/radiograph",
        json={"input_path": str(tmp_path / "missing.dcm")},
    )

    assert answer.status_code == 404


def test_the_route_reads_the_bytes_of_a_file(client, tmp_path):
    """A caller that holds the file and not a path to it is served."""
    import base64

    import cv2

    path = tmp_path / "film.png"
    cv2.imwrite(str(path), np.full((8, 8), 100, dtype=np.uint8))

    answer = client.post(
        "/image/radiograph",
        json={
            "input_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
            "file_name": "film.png",
        },
    )

    assert answer.status_code == 200, answer.text
    assert answer.json()["width"] == 8
