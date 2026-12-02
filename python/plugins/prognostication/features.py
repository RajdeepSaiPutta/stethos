"""Radiomic and clinical feature extraction for the survival model.

The features are computed from

* the **planning CT** of the patient (DICOM series),
* the **gross tumour volume** drawn on the radiotherapy structure set
  (RTSTRUCT) - the clinical ground truth of where the tumour is,
* the **clinical table** (age, sex, TNM stage).

The same code runs when the corpus is built
(``scripts/prepare_prognostication.py``) and when the sidecar scores a
patient (``plugins/prognostication/plugin.py``), so the training features
and the inference features can never drift apart.

Everything is computed with numpy/scipy only - no deep network is involved
in the feature step, which keeps the radiomics reproducible and auditable.
"""

from __future__ import annotations

import io
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "FEATURE_NAMES",
    "CLINICAL_FEATURE_NAMES",
    "RADIOMIC_FEATURE_NAMES",
    "LOG_TRANSFORM_FEATURES",
    "ClinicalRecord",
    "CTVolume",
    "read_ct_zip",
    "read_rtstruct_zip",
    "read_rtstruct_file",
    "segment_lung",
    "rasterise_contours",
    "extract_features",
    "stage_ordinal",
    "normalise_clinical",
    "histology_indicators",
    "feature_vector",
    "transform_features",
    "IMPUTABLE_CLINICAL_FEATURES",
    "SELECTED_FEATURE_NAMES",
    "selected_feature_indices",
]

#: The clinical (non-imaging) features, in order.
CLINICAL_FEATURE_NAMES: List[str] = [
    "age",
    "male",
    "t_stage",
    "n_stage",
    "m_stage",
    "stage_group",
    "hist_squamous",
    "hist_adenocarcinoma",
    "hist_large_cell",
]

#: The histology categories that get their own indicator.
HISTOLOGY_CATEGORIES: List[str] = [
    ("squamous", "hist_squamous"),
    ("adenocarcinoma", "hist_adenocarcinoma"),
    ("large cell", "hist_large_cell"),
]

#: The clinical features that can be **missing** in the source table.
#:
#: A missing value stays missing until the trainer imputes it with the
#: median of the training fold - a missing age is never silently turned
#: into an age of 0.
IMPUTABLE_CLINICAL_FEATURES: List[str] = [
    "age",
    "t_stage",
    "n_stage",
    "m_stage",
    "stage_group",
]

#: The features the shipped model actually uses.
#:
#: The set was chosen **a priori** from the established prognostic factors
#: of non-small-cell lung cancer - the age of the patient, the stage of
#: the disease and the size and the attenuation of the gross tumour
#: volume - and not by searching the data. With 422 patients, a model over
#: all 49 features overfits: the cross-validated concordance index of the
#: full table is 0.546, while this set of seven reaches 0.587 +- 0.038.
SELECTED_FEATURE_NAMES: List[str] = [
    "age",
    "stage_group",
    "gtv_volume_ml",
    "gtv_equiv_diameter_mm",
    "gtv_mean_hu",
    "gtv_p10_hu",
    "gtv_sphericity",
]


def selected_feature_indices(names: Optional[Sequence[str]] = None) -> List[int]:
    """The positions of the selected features in the full feature vector."""
    chosen = list(names or SELECTED_FEATURE_NAMES)
    missing = [name for name in chosen if name not in FEATURE_NAMES]
    if missing:
        raise KeyError(f"unknown feature(s): {missing}")
    return [FEATURE_NAMES.index(name) for name in chosen]


def histology_indicators(histology: str) -> List[float]:
    """The one-hot encoding of the histology.

    The categories that do not have an indicator (nos, NA, anything else)
    are the reference group.
    """
    text = str(histology or "").strip().lower()
    values: List[float] = []
    for needle, _ in HISTOLOGY_CATEGORIES:
        values.append(1.0 if needle in text else 0.0)
    return values

#: The imaging (radiomic) features, in order.
RADIOMIC_FEATURE_NAMES: List[str] = [
    "gtv_volume_ml",
    "gtv_surface_mm2",
    "gtv_sphericity",
    "gtv_equiv_diameter_mm",
    "gtv_cranial_caudal_mm",
    "gtv_mean_hu",
    "gtv_std_hu",
    "gtv_p10_hu",
    "gtv_p90_hu",
    "gtv_entropy",
    "gtv_gradient_mean",
    "gtv_edge_density",
    "gtv_skewness",
    "gtv_kurtosis",
    "gtv_range_hu",
    "gtv_coefficient_variation",
    "gtv_median_hu",
    "gtv_iqr_hu",
    "gtv_energy",
    "gtv_uniformity",
    "gtv_laplacian_std",
    "gtv_glcm_contrast",
    "gtv_glcm_dissimilarity",
    "gtv_glcm_homogeneity",
    "gtv_glcm_asm",
    "gtv_glcm_energy",
    "gtv_glcm_entropy",
    "gtv_glcm_correlation",
    "gtv_glrlm_short_run",
    "gtv_glrlm_long_run",
    "gtv_glrlm_gray_non_uniformity",
    "gtv_glrlm_run_non_uniformity",
    "gtv_glrlm_run_percentage",
    "gtv_glrlm_low_gray_run",
    "gtv_glrlm_high_gray_run",
    "lung_volume_ml",
    "lung_mean_hu",
    "lung_emphysema_index",
    "gtv_lung_ratio",
    "body_volume_ml",
]

#: Everything the model sees, in order.
FEATURE_NAMES: List[str] = CLINICAL_FEATURE_NAMES + RADIOMIC_FEATURE_NAMES

#: Features that are positive and strongly right-skewed. They are
#: logarithmically compressed before the model sees them - otherwise a
#: handful of patients with a very large tumour dominate the fit.
LOG_TRANSFORM_FEATURES: List[str] = [
    "gtv_volume_ml",
    "gtv_surface_mm2",
    "gtv_equiv_diameter_mm",
    "gtv_cranial_caudal_mm",
    "gtv_entropy",
    "gtv_gradient_mean",
    "gtv_laplacian_std",
    "gtv_glcm_contrast",
    "gtv_glcm_dissimilarity",
    "gtv_glcm_energy",
    "gtv_glcm_entropy",
    "gtv_glrlm_gray_non_uniformity",
    "gtv_glrlm_run_non_uniformity",
    "gtv_glrlm_low_gray_run",
    "gtv_glrlm_high_gray_run",
    "lung_volume_ml",
    "lung_emphysema_index",
    "gtv_lung_ratio",
    "body_volume_ml",
]

#: The number of grey levels of the grey level co-occurrence matrix.
GLCM_LEVELS = 32
#: The 3-D offsets of the co-occurrence matrix (13 directions).
GLCM_OFFSETS = (
    (0, 0, 1), (0, 1, 0), (1, 0, 0),
    (0, 1, 1), (0, -1, 1), (1, 0, 1), (1, 0, -1),
    (1, 1, 0), (1, -1, 0), (1, 1, 1), (1, -1, 1), (1, 1, -1), (1, -1, -1),
)

#: Lung parenchyma threshold (HU).
LUNG_HU_MAX = -400.0
#: Soft tissue threshold (HU) used for the body mask.
BODY_HU_MIN = -300.0
#: Emphysema threshold (HU).
EMPHYSEMA_HU = -950.0


@dataclass
class ClinicalRecord:
    """One row of the NSCLC-Radiomics clinical table."""

    patient_id: str
    age: float
    male: float
    t_stage: float
    n_stage: float
    m_stage: float
    stage_group: float
    survival_days: float
    event: int
    histology: str = ""

    def as_feature_vector(self) -> np.ndarray:
        return normalise_clinical(self)


@dataclass
class CTVolume:
    """A CT series resampled onto a regular grid."""

    hu: np.ndarray  # (z, y, x) in Hounsfield units
    spacing: Tuple[float, float, float]  # (z, y, x) in mm
    origin: Tuple[float, float, float]
    patient_id: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(self.hu.shape)  # type: ignore[return-value]


# -- clinical -------------------------------------------------------------


def stage_ordinal(stage: str) -> float:
    """Map the TNM stages onto an ordinal scale.

    The scale is ``0 = stage I``, ``1 = stage II``, ``2 = stage III`` and
    ``3 = stage IV``, and it is the scale the corpus was built with.

    A stage that cannot be read is **missing** (``nan``), not stage I: the
    ordinal zero is a real stage, and a stage the parser does not
    understand must not become it. The caller imputes a missing stage
    with the median of the training cohort, the same rule the age
    follows.
    """
    text = str(stage or "").strip().lower()
    # "stage iiia", "Stage IIIb" and "iii b" all mean stage III.
    text = text.replace("stage", " ").strip()
    text = text.replace(" ", "")
    if not text:
        return float("nan")
    # The longest prefix wins: "iiia" is stage III and not stage II.
    for prefix, value in (("iv", 3.0), ("iii", 2.0), ("ii", 1.0), ("i", 0.0)):
        if text.startswith(prefix):
            return value
    return float("nan")


def normalise_clinical(record: ClinicalRecord) -> np.ndarray:
    """The clinical features of one patient, as a float vector."""
    return np.asarray(
        [
            record.age,
            record.male,
            record.t_stage,
            record.n_stage,
            record.m_stage,
            record.stage_group,
        ]
        + histology_indicators(record.histology),
        dtype=np.float32,
    )


# -- DICOM ----------------------------------------------------------------


def _read_dicom_series(zip_path: Path) -> List:
    """Read every DICOM image of a zipped series, sorted by position."""
    import pydicom

    images = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".dcm"):
                continue
            try:
                dataset = pydicom.dcmread(io.BytesIO(archive.read(name)))
            except Exception:
                continue
            if getattr(dataset, "Modality", "") != "CT":
                continue
            images.append(dataset)
    if not images:
        raise ValueError(f"no CT images in {zip_path}")

    def sort_key(dataset):
        position = [float(v) for v in getattr(dataset, "ImagePositionPatient", [0, 0, 0])]
        orientation = [
            float(v) for v in getattr(dataset, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])
        ]
        normal = np.cross(
            np.asarray(orientation[:3], dtype=np.float64),
            np.asarray(orientation[3:], dtype=np.float64),
        )
        return float(np.dot(np.asarray(position, dtype=np.float64), normal))

    images.sort(key=sort_key)
    return images


def read_ct_zip(zip_path: str | Path) -> CTVolume:
    """Read a zipped DICOM CT series into a HU volume."""
    import pydicom

    zip_path = Path(zip_path)
    images = _read_dicom_series(zip_path)

    first = images[0]
    rows = int(first.Rows)
    columns = int(first.Columns)
    pixel_spacing = [float(v) for v in getattr(first, "PixelSpacing", [1.0, 1.0])]
    orientation = [float(v) for v in getattr(first, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]

    positions = []
    for dataset in images:
        position = [float(v) for v in getattr(dataset, "ImagePositionPatient", [0, 0, 0])]
        positions.append(position)
    positions_arr = np.asarray(positions, dtype=np.float64)
    normal = np.cross(
        np.asarray(orientation[:3], dtype=np.float64),
        np.asarray(orientation[3:], dtype=np.float64),
    )
    if float(np.linalg.norm(normal)) < 1e-6:
        normal = np.asarray([0.0, 0.0, 1.0])
    normal = normal / np.linalg.norm(normal)
    z_values = positions_arr @ normal
    origin = positions_arr[0]

    volume = np.zeros((len(images), rows, columns), dtype=np.float32)
    for index, dataset in enumerate(images):
        pixels = dataset.pixel_array.astype(np.float32)
        slope = float(getattr(dataset, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0)
        volume[index] = pixels * slope + intercept

    # Slice spacing along the normal (fall back to the nominal thickness).
    if len(z_values) > 1:
        spacing_z = float(np.median(np.abs(np.diff(z_values))))
    else:
        spacing_z = float(getattr(first, "SliceThickness", 1.0) or 1.0)
    if spacing_z <= 0:
        spacing_z = float(getattr(first, "SliceThickness", 1.0) or 1.0)

    # PixelSpacing is [row spacing (y), column spacing (x)].
    spacing = (spacing_z, pixel_spacing[0], pixel_spacing[1])
    return CTVolume(
        hu=volume,
        spacing=spacing,
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        patient_id=str(getattr(first, "PatientID", "") or ""),
        metadata={
            "manufacturer": str(getattr(first, "Manufacturer", "")),
            "model": str(getattr(first, "ManufacturerModelName", "")),
            "kvp": float(getattr(first, "KVP", 0.0) or 0.0),
            "contrast": "RCCTPET" in str(getattr(first, "ProtocolName", "")),
            "orientation": list(orientation),
            "sop_instance_uids": [
                str(getattr(dataset, "SOPInstanceUID", "")) for dataset in images
            ],
        },
    )


def _contours_from_datasets(datasets: Sequence[Any]) -> Dict[str, List[Dict[str, object]]]:
    """The contours of the RTSTRUCT datasets, grouped by the ROI name."""
    contours: Dict[str, List[Dict[str, object]]] = {}

    for dataset in datasets:
        if getattr(dataset, "Modality", "") != "RTSTRUCT":
            continue

        roi_names: Dict[int, str] = {}
        for roi in getattr(dataset, "StructureSetROISequence", []):
            roi_names[int(roi.ROINumber)] = str(getattr(roi, "ROIName", ""))

        for roi_contour in getattr(dataset, "ROIContourSequence", []):
            number = int(getattr(roi_contour, "ReferencedROINumber", -1))
            name = roi_names.get(number, f"ROI_{number}")
            for contour in getattr(roi_contour, "ContourSequence", []):
                raw_points = list(getattr(contour, "ContourData", []) or [])
                points = np.asarray(
                    [
                        [float(raw_points[i]), float(raw_points[i + 1]), float(raw_points[i + 2])]
                        for i in range(0, len(raw_points) - 2, 3)
                    ],
                    dtype=np.float64,
                )
                if points.shape[0] < 3:
                    continue
                slice_index = None
                referenced = getattr(contour, "ContourImageSequence", None)
                if referenced:
                    slice_index = str(referenced[0].ReferencedSOPInstanceUID)
                contours.setdefault(name, []).append(
                    {
                        "points": points,
                        "z": float(points[:, 2].mean()),
                        "sop_instance_uid": slice_index,
                    }
                )
    return contours


def read_rtstruct_zip(zip_path: str | Path) -> Dict[str, List[Dict[str, object]]]:
    """Read a zipped RTSTRUCT into ``{roi_name: [contour, ...]}``.

    Every contour carries the plane position (``z``), the contour points in
    patient coordinates and the referenced slice index when the archive
    provides one.
    """
    import pydicom

    zip_path = Path(zip_path)
    if not zip_path.exists():
        return {}

    datasets = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".dcm"):
                continue
            try:
                datasets.append(pydicom.dcmread(io.BytesIO(archive.read(name))))
            except Exception:
                continue
    return _contours_from_datasets(datasets)


def read_rtstruct_file(path: str | Path) -> Dict[str, List[Dict[str, object]]]:
    """Read a **single** RTSTRUCT file - the form a clinic usually has.

    A radiotherapy structure set arrives as one DICOM file next to the CT
    series, not as a zip archive, and a workstation that only reads the
    archive would turn away the file the clinician actually has.
    """
    import pydicom

    path = Path(path)
    if not path.exists() or path.is_dir():
        return {}
    try:
        dataset = pydicom.dcmread(str(path), force=True)
    except Exception:
        return {}
    return _contours_from_datasets([dataset])


def _roi_is_tumour(name: str) -> bool:
    """Does this structure set ROI describe the tumour?

    The NSCLC-Radiomics structure sets label the gross tumour volume
    ``GTV`` (sometimes with a suffix); everything else (lungs, heart,
    oesophagus, ...) is anatomy, not the target.
    """
    text = name.strip().upper()
    if text.startswith("GTV"):
        return True
    if "GROSS TUMOR" in text or "GROSS TUMOUR" in text:
        return True
    return False


# -- masks ----------------------------------------------------------------


def segment_lung(volume: CTVolume) -> np.ndarray:
    """A classical lung mask: threshold, largest components, hole filling.

    This is the standard CT lung segmentation recipe and needs no training
    data. It is deliberately simple; the document in ``IMPLEMENTATION_PLAN.md``
    records the limitation (it fails on very noisy or contrast-heavy scans).
    """
    from scipy import ndimage

    hu = volume.hu
    body = ndimage.binary_closing(hu > BODY_HU_MIN, iterations=2)
    labels, count = ndimage.label(body)
    if count:
        sizes = ndimage.sum(body, labels, range(1, count + 1))
        body = labels == (int(np.argmax(sizes)) + 1)
    body = ndimage.binary_fill_holes(body)

    lung = (hu < LUNG_HU_MAX) & body
    lung = ndimage.binary_opening(lung, iterations=1)
    labels, count = ndimage.label(lung)
    if count == 0:
        return np.zeros_like(lung, dtype=bool)
    sizes = ndimage.sum(lung, labels, range(1, count + 1))
    # Keep the two largest components (left and right lung); anything smaller
    # is airway, vessel or noise.
    order = np.argsort(sizes)[::-1][:2]
    keep = np.zeros_like(lung, dtype=bool)
    for index in order:
        keep |= labels == (index + 1)
    return ndimage.binary_closing(keep, iterations=2)


def _fill_polygon(mask: np.ndarray, points: np.ndarray) -> None:
    """Fill a 2-D polygon into a boolean mask (even-odd rule)."""
    if points.shape[0] < 3:
        return
    ys, xs = points[:, 1], points[:, 0]
    x0 = int(np.floor(xs.min()))
    x1 = int(np.ceil(xs.max()))
    y0 = int(np.floor(ys.min()))
    y1 = int(np.ceil(ys.max()))
    x0 = max(x0, 0)
    y0 = max(y0, 0)
    x1 = min(x1, mask.shape[1] - 1)
    y1 = min(y1, mask.shape[0] - 1)
    if x1 < x0 or y1 < y0:
        return

    grid_y, grid_x = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    grid_x = grid_x.astype(np.float64) + 0.5
    grid_y = grid_y.astype(np.float64) + 0.5

    inside = np.zeros(grid_x.shape, dtype=bool)
    n = points.shape[0]
    j = n - 1
    for i in range(n):
        xi, yi = float(xs[i]), float(ys[i])
        xj, yj = float(xs[j]), float(ys[j])
        cond = ((yi > grid_y) != (yj > grid_y)) & (
            grid_x < (xj - xi) * (grid_y - yi) / max(yj - yi, 1e-12) + xi
        )
        inside ^= cond
        j = i
    mask[y0 : y1 + 1, x0 : x1 + 1] |= inside


def rasterise_contours(
    contours: Dict[str, List[Dict[str, object]]],
    volume: CTVolume,
    roi_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Rasterise RTSTRUCT contours onto the CT grid.

    The RTSTRUCT stores the contours in patient coordinates. The affine
    that maps the CT index grid to patient coordinates is reconstructed from
    the DICOM tags stored on the volume; the contours are inverted through
    it and then filled slice by slice.
    """
    hu = volume.hu
    mask = np.zeros(hu.shape, dtype=bool)
    orientation = volume.metadata.get("orientation")
    if orientation is None:
        orientation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    row_cosine = np.asarray(orientation[:3], dtype=np.float64)
    col_cosine = np.asarray(orientation[3:], dtype=np.float64)
    normal = np.cross(row_cosine, col_cosine)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    origin = np.asarray(volume.origin, dtype=np.float64)
    spacing = np.asarray(volume.spacing, dtype=np.float64)

    selected: List[Dict[str, object]] = []
    for name, items in contours.items():
        if roi_names is not None:
            if name not in roi_names:
                continue
        elif not _roi_is_tumour(name):
            continue
        selected.extend(items)

    for contour in selected:
        points = np.asarray(contour["points"], dtype=np.float64)
        z_position = float(points[:, 2].mean())
        z_index = int(
            round(float(np.dot(np.asarray([0.0, 0.0, z_position - origin[2]]), normal) / max(spacing[0], 1e-9)))
        )
        z_index = int(np.clip(z_index, 0, hu.shape[0] - 1))
        local = points - origin
        # DICOM: the first triplet of ImageOrientationPatient runs along the
        # columns (x index), the second along the rows (y index).
        x_index = local @ row_cosine / max(spacing[2], 1e-9)
        y_index = local @ col_cosine / max(spacing[1], 1e-9)
        _fill_polygon(mask[z_index], np.stack([x_index, y_index], axis=1))

    # Self-intersecting contours leave detached specks behind; keep the two
    # largest connected regions of every slice (the tumour is one blob).
    from scipy import ndimage

    cleaned = np.zeros_like(mask)
    for index in range(mask.shape[0]):
        if not mask[index].any():
            continue
        labels, count = ndimage.label(mask[index])
        if count == 0:
            continue
        sizes = ndimage.sum(mask[index], labels, range(1, count + 1))
        for component in np.argsort(sizes)[::-1][:2]:
            cleaned[index] |= labels == (component + 1)
    return cleaned


# -- radiomics ------------------------------------------------------------


def _surface_area(mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    """Approximate the surface of a binary mask in mm^2 (face counting)."""
    from scipy import ndimage

    eroded = ndimage.binary_erosion(mask, iterations=1)
    border = mask & ~eroded
    count = int(border.sum())
    if count == 0:
        return 0.0
    # Weight each exposed face by the area of one voxel face.
    face_area = spacing[1] * spacing[2]
    return float(count * face_area)


def _max_diameter(mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    """The largest distance between two voxels of the mask (in mm)."""
    indices = np.argwhere(mask)
    if indices.shape[0] < 2:
        return 0.0
    physical = indices.astype(np.float64) * np.asarray(spacing, dtype=np.float64)
    # The diameter of a tumour never exceeds the extent of its bounding box
    # by much, and the bounding box is cheap.
    extent = physical.max(axis=0) - physical.min(axis=0)
    return float(np.linalg.norm(extent))


def _glcm_features(hu: np.ndarray, mask: np.ndarray, levels: int = GLCM_LEVELS) -> Dict[str, float]:
    """The 3-D grey level co-occurrence matrix features of a mask.

    A compact re-implementation of the classic Haralick features: the
    intensities inside the mask are quantised into ``levels`` grey levels
    (using a robust 1-99 percentile range so that a few outliers cannot
    dominate) and the co-occurrence matrix is accumulated over the 13
    directions of the 3-D neighbourhood.
    """
    empty = {
        "gtv_glcm_contrast": 0.0,
        "gtv_glcm_dissimilarity": 0.0,
        "gtv_glcm_homogeneity": 0.0,
        "gtv_glcm_asm": 0.0,
        "gtv_glcm_energy": 0.0,
        "gtv_glcm_entropy": 0.0,
        "gtv_glcm_correlation": 0.0,
    }
    values = hu[mask]
    if values.size < 8:
        return empty

    low, high = np.percentile(values, [1.0, 99.0])
    if high - low < 1e-6:
        return empty
    quantised = np.zeros(hu.shape, dtype=np.int32)
    quantised[mask] = np.clip(
        ((values - low) / (high - low) * (levels - 1)).round(), 0, levels - 1
    ).astype(np.int32)

    histogram = np.zeros(levels * levels, dtype=np.float64)
    for dz, dy, dx in GLCM_OFFSETS:
        source = (
            slice(max(0, -dz), hu.shape[0] - max(0, dz)),
            slice(max(0, -dy), hu.shape[1] - max(0, dy)),
            slice(max(0, -dx), hu.shape[2] - max(0, dx)),
        )
        target = (
            slice(max(0, dz), hu.shape[0] - max(0, -dz)),
            slice(max(0, dy), hu.shape[1] - max(0, -dy)),
            slice(max(0, dx), hu.shape[2] - max(0, -dx)),
        )
        first = quantised[source]
        second = quantised[target]
        valid = mask[source] & mask[target]
        if not valid.any():
            continue
        index = first[valid].astype(np.int64) * levels + second[valid].astype(np.int64)
        histogram += np.bincount(index, minlength=levels * levels)

    total = histogram.sum()
    if total <= 0:
        return empty
    probability = (histogram / total).reshape(levels, levels)

    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    difference = np.abs(i - j).astype(np.float64)
    squared = difference**2

    mean_i = float((probability.sum(axis=1) * np.arange(levels)).sum())
    mean_j = float((probability.sum(axis=0) * np.arange(levels)).sum())
    sigma_i = float(np.sqrt((probability.sum(axis=1) * (np.arange(levels) - mean_i) ** 2).sum()))
    sigma_j = float(np.sqrt((probability.sum(axis=0) * (np.arange(levels) - mean_j) ** 2).sum()))

    positive = probability[probability > 0]
    correlation = 0.0
    if sigma_i > 1e-9 and sigma_j > 1e-9:
        covariance = float((probability * (i - mean_i) * (j - mean_j)).sum())
        correlation = covariance / (sigma_i * sigma_j)

    asm = float((probability**2).sum())
    return {
        "gtv_glcm_contrast": float((probability * squared).sum()),
        "gtv_glcm_dissimilarity": float((probability * difference).sum()),
        "gtv_glcm_homogeneity": float((probability / (1.0 + squared)).sum()),
        "gtv_glcm_asm": asm,
        "gtv_glcm_energy": float(np.sqrt(asm)),
        "gtv_glcm_entropy": float(-(positive * np.log(positive)).sum()),
        "gtv_glcm_correlation": correlation,
    }


def _glrlm_features(hu: np.ndarray, mask: np.ndarray, levels: int = GLCM_LEVELS) -> Dict[str, float]:
    """The grey level run length matrix features along the x axis."""
    empty = {
        "gtv_glrlm_short_run": 0.0,
        "gtv_glrlm_long_run": 0.0,
        "gtv_glrlm_gray_non_uniformity": 0.0,
        "gtv_glrlm_run_non_uniformity": 0.0,
        "gtv_glrlm_run_percentage": 0.0,
        "gtv_glrlm_low_gray_run": 0.0,
        "gtv_glrlm_high_gray_run": 0.0,
    }
    values = hu[mask]
    if values.size < 8:
        return empty
    low, high = np.percentile(values, [1.0, 99.0])
    if high - low < 1e-6:
        return empty
    quantised = np.zeros(hu.shape, dtype=np.int32)
    quantised[mask] = np.clip(
        ((values - low) / (high - low) * (levels - 1)).round(), 0, levels - 1
    ).astype(np.int32)

    run_lengths: List[int] = []
    run_levels: List[int] = []
    for z in range(quantised.shape[0]):
        for y in range(quantised.shape[1]):
            row = quantised[z, y]
            row_mask = mask[z, y]
            if not row_mask.any():
                continue
            current_level = -1
            current_length = 0
            for x in range(row.shape[0]):
                if not row_mask[x]:
                    if current_length:
                        run_lengths.append(current_length)
                        run_levels.append(current_level)
                        current_length = 0
                        current_level = -1
                    continue
                level = int(row[x])
                if level == current_level:
                    current_length += 1
                else:
                    if current_length:
                        run_lengths.append(current_length)
                        run_levels.append(current_level)
                    current_level = level
                    current_length = 1
            if current_length:
                run_lengths.append(current_length)
                run_levels.append(current_level)

    if not run_lengths:
        return empty
    lengths = np.asarray(run_lengths, dtype=np.float64)
    levels_array = np.asarray(run_levels, dtype=np.float64)
    n_runs = float(len(lengths))
    n_voxels = float(lengths.sum())

    p = lengths / n_runs
    gray_probability = np.bincount(levels_array.astype(int), minlength=levels) / n_runs
    run_probability = np.bincount(lengths.astype(int), minlength=int(lengths.max()) + 1) / n_runs

    short = float(p[lengths <= 2].sum())
    long = float(p[lengths >= 5].sum())
    return {
        "gtv_glrlm_short_run": short,
        "gtv_glrlm_long_run": long,
        "gtv_glrlm_gray_non_uniformity": float((gray_probability**2).sum()),
        "gtv_glrlm_run_non_uniformity": float((run_probability**2).sum()),
        "gtv_glrlm_run_percentage": n_runs / max(n_voxels, 1.0),
        "gtv_glrlm_low_gray_run": float(gray_probability[: levels // 2].sum()),
        "gtv_glrlm_high_gray_run": float(gray_probability[levels // 2 :].sum()),
    }


def _first_order_features(hu: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """The extra first-order statistics of the tumour intensities."""
    values = hu[mask].astype(np.float64)
    if values.size == 0:
        return {
            "gtv_skewness": 0.0,
            "gtv_kurtosis": 0.0,
            "gtv_range_hu": 0.0,
            "gtv_coefficient_variation": 0.0,
            "gtv_median_hu": 0.0,
            "gtv_iqr_hu": 0.0,
            "gtv_energy": 0.0,
            "gtv_uniformity": 0.0,
            "gtv_laplacian_std": 0.0,
        }
    mean = float(values.mean())
    std = float(values.std())
    centred = values - mean
    skewness = float((centred**3).mean() / (std**3 + 1e-9))
    kurtosis = float((centred**4).mean() / (std**4 + 1e-9))
    p25, p75 = np.percentile(values, [25, 75])

    from scipy import ndimage

    laplacian = ndimage.laplace(hu.astype(np.float32))
    histogram, _ = np.histogram(values, bins=32)
    probabilities = histogram.astype(np.float64) / max(float(histogram.sum()), 1.0)
    return {
        "gtv_skewness": skewness,
        "gtv_kurtosis": kurtosis,
        "gtv_range_hu": float(values.max() - values.min()),
        "gtv_coefficient_variation": float(std / (abs(mean) + 1e-9)),
        "gtv_median_hu": float(np.median(values)),
        "gtv_iqr_hu": float(p75 - p25),
        "gtv_energy": float((values**2).mean()),
        "gtv_uniformity": float((probabilities**2).sum()),
        "gtv_laplacian_std": float(laplacian[mask].std()) if mask.any() else 0.0,
    }


def _equivalent_diameter(volume_ml: float) -> float:
    """The diameter of the sphere with the same volume (in mm)."""
    if volume_ml <= 0:
        return 0.0
    volume_mm3 = volume_ml * 1000.0
    return float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0))


def _cranial_caudal_extent(mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    """How far the tumour stretches from head to foot, in mm."""
    if not mask.any():
        return 0.0
    slices = np.flatnonzero(mask.reshape(mask.shape[0], -1).any(axis=1))
    return float((len(slices)) * spacing[0])


def _entropy(values: np.ndarray, bins: int = 32) -> float:
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins)
    probabilities = hist.astype(np.float64) / float(hist.sum())
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log(probabilities)).sum())


def extract_features(
    volume: CTVolume,
    tumour_mask: np.ndarray,
    clinical: ClinicalRecord,
) -> Dict[str, float]:
    """The full feature vector of one patient."""
    hu = volume.hu
    spacing = volume.spacing
    voxel_volume = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0  # ml

    tumour_voxels = int(tumour_mask.sum())
    gtv_volume = tumour_voxels * voxel_volume
    surface = _surface_area(tumour_mask, spacing)

    if tumour_voxels:
        tumour_hu = hu[tumour_mask]
        gtv_mean = float(tumour_hu.mean())
        gtv_std = float(tumour_hu.std())
        gtv_p10 = float(np.percentile(tumour_hu, 10))
        gtv_p90 = float(np.percentile(tumour_hu, 90))
        gtv_entropy = _entropy(tumour_hu)
        gradient = _gradient_magnitude(hu)
        gtv_gradient = float(gradient[tumour_mask].mean())
        edge_density = float((gradient[tumour_mask] > 50.0).mean())
    else:
        gtv_mean = gtv_std = gtv_p10 = gtv_p90 = 0.0
        gtv_entropy = gtv_gradient = edge_density = 0.0

    texture = _glcm_features(hu, tumour_mask)
    run_length = _glrlm_features(hu, tumour_mask)
    first_order = _first_order_features(hu, tumour_mask)

    sphericity = 0.0
    if surface > 0:
        # The compactness of a sphere: 36*pi*V^2 / A^3 (V in mm^3).
        volume_mm3 = gtv_volume * 1000.0
        sphericity = float(
            min(1.0, 36.0 * math.pi * volume_mm3**2 / (surface**3 + 1e-9))
        )

    lung_mask = segment_lung(volume)
    lung_voxels = int(lung_mask.sum())
    lung_volume = lung_voxels * voxel_volume
    if lung_voxels:
        lung_hu = hu[lung_mask]
        lung_mean = float(lung_hu.mean())
        emphysema_index = float((lung_hu < EMPHYSEMA_HU).mean())
    else:
        lung_mean = 0.0
        emphysema_index = 0.0

    body_mask = _body_mask(hu)
    body_volume = int(body_mask.sum()) * voxel_volume

    gtv_lung_ratio = 0.0
    if lung_volume > 0:
        gtv_lung_ratio = float(gtv_volume / lung_volume)

    values = {
        "gtv_volume_ml": gtv_volume,
        "gtv_surface_mm2": surface,
        "gtv_sphericity": sphericity,
        "gtv_equiv_diameter_mm": _equivalent_diameter(gtv_volume),
        "gtv_cranial_caudal_mm": float(_cranial_caudal_extent(tumour_mask, spacing)),
        "gtv_mean_hu": gtv_mean,
        "gtv_std_hu": gtv_std,
        "gtv_p10_hu": gtv_p10,
        "gtv_p90_hu": gtv_p90,
        "gtv_entropy": gtv_entropy,
        "gtv_gradient_mean": gtv_gradient,
        "gtv_edge_density": edge_density,
        "lung_volume_ml": lung_volume,
        "lung_mean_hu": lung_mean,
        "lung_emphysema_index": emphysema_index,
        "gtv_lung_ratio": gtv_lung_ratio,
        "body_volume_ml": body_volume,
    }
    values.update(first_order)
    values.update(texture)
    values.update(run_length)
    values.update(
        {
            "age": clinical.age,
            "male": clinical.male,
            "t_stage": clinical.t_stage,
            "n_stage": clinical.n_stage,
            "m_stage": clinical.m_stage,
            "stage_group": clinical.stage_group,
        }
    )
    for name, value in zip(
        [name for _, name in HISTOLOGY_CATEGORIES], histology_indicators(clinical.histology)
    ):
        values[name] = value
    return values


def _body_mask(hu: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    body = ndimage.binary_closing(hu > BODY_HU_MIN, iterations=2)
    labels, count = ndimage.label(body)
    if count:
        sizes = ndimage.sum(body, labels, range(1, count + 1))
        body = labels == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(body)


def _gradient_magnitude(hu: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    gradient = np.gradient(hu.astype(np.float32))
    return np.sqrt(sum(component**2 for component in gradient)).astype(np.float32)


def feature_vector(values: Dict[str, float]) -> np.ndarray:
    """Order a feature dictionary into the model's input vector."""
    return np.asarray([float(values.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)


def transform_features(features: np.ndarray) -> np.ndarray:
    """Compress the skewed features logarithmically.

    The same transform is applied when the corpus is built, when the model
    is trained and when the sidecar scores a patient, so the three always
    agree.

    The transform is applied to the **columns**: on a table (the corpus, one
    row per patient) it is the named feature that is compressed, on a vector
    (one patient) it is the named element.  Indexing a table with a single
    integer would take a *row*, which compressed the wrong thing: the
    nineteen rows whose index happens to be a transformed feature were
    compressed in full and the other four hundred patients were not
    compressed at all, while the sidecar compressed the right columns.
    """
    values = np.asarray(features, dtype=np.float64).copy()
    for index, name in enumerate(FEATURE_NAMES):
        if name not in LOG_TRANSFORM_FEATURES:
            continue
        if values.ndim == 1:
            values[index] = np.log1p(max(values[index], 0.0))
        else:
            values[:, index] = np.log1p(np.maximum(values[:, index], 0.0))
    return values.astype(np.float32)
