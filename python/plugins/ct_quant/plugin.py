"""Sidecar inference plugin for the CT quantitative model.

Takes a chest CT (NIfTI or a NumPy volume), runs the dense head over a
sliding window and returns the quantitative report a pulmonologist actually
reads:

* lung volume (ml)
* LAV% (the volume fraction of the lung below -950 HU - the emphysema index)
* GG% (the volume fraction between -700 and -250 HU - ground-glass burden)
* mean HU of the lung
* the absolute volume of every parenchymal tissue class

The model predicts the **lung region** on a (1, 2, 2) mm grid. The report
is then the standard quantitative-CT measurement: the predicted mask is
brought back to the native 1 mm grid and the real HU is thresholded inside
it. That is exactly how LAV% and GG% are defined, so no information is lost
between the scan and the number - in particular the small emphysematous
clusters that a 2 mm class map would average away.

Two auxiliary heads run alongside as cross-checks: the local attenuation
(mean lung HU per block) and a four-class tissue map.

Inference runs through ONNX Runtime (CUDA execution provider when available,
CPU otherwise); the model is loaded lazily by the shared ``ModelManager``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from plugins.base import InferenceInput, InferenceOutput, ModalityMetadata, ModalityPlugin

logger = logging.getLogger(__name__)

__all__ = ["CTQuantPlugin", "register_ct_quant_plugin"]

#: Tissue classes in the order the model predicts them.
TISSUE_NAMES = ["normal", "emphysema", "ground_glass", "solid"]

#: Patch size and sliding-window stride in voxels (1 mm isotropic).
PATCH_SIZE = (96, 96, 96)
STRIDE = (48, 48, 48)

#: The dense head predicts at 1 mm through-plane and 2 mm in-plane.
OUTPUT_FACTORS = (1, 2, 2)

HU_MIN = -1024.0
HU_MAX = 1976.0

#: Clinical thresholds the report uses.
EMPHYSEMA_HU = -950.0
NORMAL_HU = -700.0
GROUND_GLASS_HU = -250.0
SOLID_HU = -250.0


def _looks_like_hounsfield(volume: np.ndarray) -> bool:
    """Does this volume carry Hounsfield units?

    A CT that was written as an 8-bit windowed image holds values between
    0 and 255; the attenuation is gone and cannot be recovered.  The
    same is true of a volume that was normalised to the range 0…1.
    Such a file has to be refused with a clear reason: the model would
    otherwise answer "there is no lung" for a chest full of lung, and a
    reader would believe it.
    """
    if volume.size == 0:
        return False
    lowest = float(np.min(volume))
    highest = float(np.max(volume))
    if lowest >= 0.0 and highest <= 255.0:
        # Air is around -1000 HU; a volume that never goes below zero
        # is not in Hounsfield units.
        return False
    return True


def _load_volume(path: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Load a CT volume as float32 HU plus its voxel spacing in mm."""
    suffix = Path(path).suffix.lower()
    if suffix in (".nii", ".gz", ".nii.gz"):
        import nibabel as nib

        image = nib.load(path)
        volume = np.asanyarray(image.dataobj).astype(np.float32)
        spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
        if not _looks_like_hounsfield(volume):
            raise ValueError(
                "this file does not carry Hounsfield units - it holds values "
                f"between {float(np.min(volume)):.0f} and "
                f"{float(np.max(volume)):.0f}, which is what an 8-bit "
                "windowed image looks like. The attenuation is not in the "
                "file, so no quantitative measurement can be made from it."
            )
        return volume, spacing
    if suffix == ".npy":
        volume = np.load(path).astype(np.float32)
        if not _looks_like_hounsfield(volume):
            raise ValueError(
                "this file does not carry Hounsfield units - it holds values "
                f"between {float(np.min(volume)):.0f} and "
                f"{float(np.max(volume)):.0f}. The attenuation is not in the "
                "file, so no quantitative measurement can be made from it."
            )
        return volume, (1.0, 1.0, 1.0)
    raise ValueError(f"unsupported CT volume format: {suffix}")


def _resample_isotropic(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    target: float = 1.0,
    order: int = 1,
) -> np.ndarray:
    """Trilinearly resample a volume to isotropic spacing.

    A native voxel of 1.5 mm has to become 1.5 voxels of 1 mm, so the
    zoom factor is ``spacing / target`` - not the other way round.

    ``order=0`` keeps a binary mask binary; it is used for the expert
    masks, where interpolating would invent voxels that are neither
    lung nor background.
    """
    from scipy.ndimage import zoom

    factors = [float(s) / target for s in spacing]
    if all(abs(f - 1.0) < 1e-3 for f in factors):
        return volume
    return zoom(volume, factors, order=order, mode="nearest", prefilter=False)


def _normalise(hu: np.ndarray) -> np.ndarray:
    """Scale HU into the range the encoder was trained on."""
    scaled = (hu + 1000.0) / 1000.0
    return np.clip(scaled, -1.1, 3.0).astype(np.float32)


def _tissue_from_hu(hu: np.ndarray) -> np.ndarray:
    """Categorical tissue labels (1..4, 0 = background) from a HU map."""
    labels = np.zeros(hu.shape, dtype=np.int64)
    labels[hu < EMPHYSEMA_HU] = 2
    labels[(hu >= EMPHYSEMA_HU) & (hu < NORMAL_HU)] = 1
    labels[(hu >= NORMAL_HU) & (hu < SOLID_HU)] = 3
    labels[hu >= SOLID_HU] = 4
    return labels


def _upsample(values: np.ndarray, order: int = 1) -> np.ndarray:
    """Bring a (1, 2, 2) mm grid back to the native 1 mm grid."""
    from scipy.ndimage import zoom

    # ``OUTPUT_FACTORS`` says how many native voxels one output cell
    # covers, so the grid grows by exactly that factor.
    factors = tuple(float(f) for f in OUTPUT_FACTORS)
    return zoom(values, factors, order=order, mode="nearest", prefilter=False)


def _patient_envelope(volume: np.ndarray) -> np.ndarray:
    """The region **inside** the patient, computed one axial slice at a time.

    The sliding window sees the air around the patient as well, and a
    patch of that air is not what the network was trained on: it paints
    lung outside the chest - twelve litres of it on a whole-body scan.
    The envelope removes that air.

    The envelope is built in **2D**, slice by slice, because in 3D the
    lungs are connected to the outside air through the trachea, and a 3D
    hole filling would leave the lungs out of the body.  In an axial
    slice the chest wall closes around the lung, so a 2D hole filling
    captures the lung and nothing else.  The body is the largest
    connected component of the soft tissue, so the scanner table is not
    mistaken for the patient.
    """
    from scipy.ndimage import binary_fill_holes, label

    body = volume > -300.0
    envelope = np.zeros(volume.shape, dtype=bool)
    for z in range(volume.shape[2]):
        sl = body[:, :, z]
        if not sl.any():
            continue
        labels, count = label(sl)
        if count > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            sl = labels == int(np.argmax(sizes))
        envelope[:, :, z] = binary_fill_holes(sl)
    return envelope


def _pool_max(
    values: np.ndarray, factors: Tuple[int, int, int] = OUTPUT_FACTORS
) -> np.ndarray:
    """Max-pool a native-grid array down to the model's output grid.

    One output cell covers ``1 x 2 x 2`` native voxels, so a cell is
    inside the patient when any of its native voxels is.
    """
    d, h, w = values.shape
    fd, fh, fw = factors
    blocks = values.reshape(d // fd, fd, h // fh, fh, w // fw, fw)
    return blocks.max(axis=(1, 3, 5))


def _pool_mean(
    values: np.ndarray, factors: Tuple[int, int, int] = OUTPUT_FACTORS
) -> np.ndarray:
    """Mean-pool a native-grid array down to the model's output grid.

    The pooling runs over strided views instead of a reshaped copy: a
    whole-body CT is 200 million voxels, and a float32 copy of it would
    cost 800 megabytes.
    """
    d, h, w = values.shape
    fd, fh, fw = factors
    out = np.zeros((d // fd, h // fh, w // fw), dtype=np.float32)
    for i in range(fd):
        for j in range(fh):
            for k in range(fw):
                out += values[i::fd, j::fh, k::fw]
    out /= float(fd * fh * fw)
    return out


def _clean_lung_mask(
    mask_prob: np.ndarray,
    envelope: np.ndarray,
    pooled_hu: np.ndarray,
    threshold: float = 0.5,
    min_component_ml: float = 20.0,
    min_component_fraction: float = 0.15,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Turn the probability map into a mask a clinician can trust.

    Three steps, all of them standard in lung segmentation:

    1. threshold the probability,
    2. keep what is inside the patient,
    3. drop the connected components that are too small, too faint or too
       solid to be a lung.

    The component filter is what keeps the sliding window from painting
    the abdomen of a trauma scan as lung: one false-positive window
    covers a whole 96 mm cube, and without the filter those cubes add up
    to litres of "lung" around the patient.
    """
    from scipy.ndimage import label

    mask = mask_prob > threshold
    inside = _pool_max(envelope)
    constrained = mask & inside
    report: Dict[str, float] = {
        "threshold": float(threshold),
        "components_raw": 0.0,
        "components_kept": 0.0,
        "voxels_raw": float(mask.sum()),
        "voxels_kept": float(constrained.sum()),
    }
    if not constrained.any():
        # The envelope found no patient - keep the raw prediction rather
        # than reporting an empty lung.
        report["components_kept"] = 0.0
        return mask, report

    labels, count = label(constrained)
    if count <= 1:
        report["components_raw"] = float(count)
        report["components_kept"] = float(count)
        return constrained, report

    cell_ml = 0.001 * float(np.prod(OUTPUT_FACTORS))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    # The mean attenuation of every component: lung is air, so a
    # component that averages above -300 HU is soft tissue.  The sum is
    # taken with one pass over the array - a comparison per component
    # would be quadratic, and a whole-body CT has millions of voxels.
    sums = np.bincount(
        labels.ravel(), weights=pooled_hu.ravel().astype(np.float64), minlength=count + 1
    )
    mean_hu = (sums[1:] / np.maximum(sizes[1:], 1)).astype(np.float32)
    volumes = sizes[1:] * cell_ml
    largest = float(volumes.max())
    keep = np.ones(count, dtype=bool)
    for index in range(count):
        volume_ml = float(volumes[index])
        if volume_ml < min_component_ml:
            keep[index] = False
            continue
        if mean_hu[index] > -300.0:
            keep[index] = False
            continue
        if volume_ml < min_component_fraction * largest:
            keep[index] = False

    kept_ids = np.where(keep)[0] + 1
    if len(kept_ids) == 0:
        # Nothing survived: keep the largest component rather than
        # reporting no lung at all.
        kept_ids = np.array([int(np.argmax(volumes)) + 1])
    cleaned = np.isin(labels, kept_ids)

    report["components_raw"] = float(count)
    report["components_kept"] = float(len(kept_ids))
    report["voxels_kept"] = float(cleaned.sum())
    return cleaned, report


def _window_starts(length: int, patch: int, stride: int) -> List[int]:
    """Sliding-window start offsets that cover ``length`` completely."""
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def _pad_to(volume: np.ndarray, minimum: Tuple[int, int, int], value: float = HU_MIN) -> np.ndarray:
    """Pad the end of every axis so the volume fits the requested size."""
    pad: List[Tuple[int, int]] = []
    for axis in range(3):
        missing = minimum[axis] - volume.shape[axis]
        pad.append((0, max(0, missing)))
    if any(width for _, width in pad):
        volume = np.pad(volume, pad, mode="constant", constant_values=value)
    return volume


def _minimum_shape(shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Smallest volume the sliding window can work with.

    Every axis has to be at least one patch long, and the two in-plane axes
    have to be even because the dense head halves them.
    """
    result = []
    for axis, size in enumerate(shape):
        needed = max(PATCH_SIZE[axis], size)
        if axis in (1, 2) and needed % 2:
            needed += 1
        result.append(needed)
    return tuple(result)


class CTQuantPlugin(ModalityPlugin):
    """Quantitative parenchymal analysis of a chest CT."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "ct_quant_v2", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="ct_quant",
            display_name="CT Quantitative Analysis",
            version="1.0",
            description=(
                "Segments the lung and quantifies the parenchyma: lung volume, "
                "LAV% (emphysema index below -950 HU), GG% (ground-glass burden "
                "between -700 and -250 HU), mean lung HU and the volume of every "
                "tissue class."
            ),
            input_types=["application/x-nifti", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=2048,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["ct", "quantitative", "copd", "ild"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is not None:
            return
        if self.model_manager is not None:
            self._session = self.model_manager.get(self.model_key)
            return
        raise RuntimeError(
            f"model {self.model_key} is not registered in the model manager"
        )

    def unload_model(self) -> None:
        self._session = None

    # -- pipeline ----------------------------------------------------------

    def preprocess(self, input_data: InferenceInput) -> Dict[str, Any]:
        volume, spacing = _load_volume(str(input_data.data_path))
        if volume.ndim != 3:
            raise ValueError(f"expected a 3D volume, got shape {volume.shape}")
        volume = _resample_isotropic(volume, spacing)
        volume = np.clip(volume, HU_MIN, HU_MAX).astype(np.float32)
        # The sliding window needs at least one full patch per axis and even
        # in-plane dimensions (the dense head halves them).
        volume = _pad_to(volume, _minimum_shape(volume.shape))
        return {
            "volume": volume,
            "original_shape": tuple(volume.shape),
            # The spacing of the scan as it was read, so that a reference
            # mask can be brought onto the same grid.
            "spacing": spacing,
        }

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Dict[str, Any]:
        if self._session is None:
            self.load_model()
        volume = preprocessed["volume"]
        depth, height, width = volume.shape

        out_depth = depth // OUTPUT_FACTORS[0]
        out_height = height // OUTPUT_FACTORS[1]
        out_width = width // OUTPUT_FACTORS[2]

        mask_acc = np.zeros((out_depth, out_height, out_width), dtype=np.float32)
        tissue_acc = np.zeros((4, out_depth, out_height, out_width), dtype=np.float32)
        hu_acc = np.zeros((out_depth, out_height, out_width), dtype=np.float32)
        counts = np.zeros((out_depth, out_height, out_width), dtype=np.float32)
        starts_d = _window_starts(depth, PATCH_SIZE[0], STRIDE[0])
        starts_h = _window_starts(height, PATCH_SIZE[1], STRIDE[1])
        starts_w = _window_starts(width, PATCH_SIZE[2], STRIDE[2])

        input_name = self._session.get_inputs()[0].name
        output_names = [o.name for o in self._session.get_outputs()]

        # The patches are pushed through the network in batches - the graph
        # has a dynamic batch axis, and a single 96^3 patch costs about a
        # second on the CPU.
        windows = []
        for d0 in starts_d:
            for h0 in starts_h:
                for w0 in starts_w:
                    window = volume[
                        d0 : d0 + PATCH_SIZE[0],
                        h0 : h0 + PATCH_SIZE[1],
                        w0 : w0 + PATCH_SIZE[2],
                    ]
                    windows.append((d0, h0, w0, _normalise(window)))

        batch_size = int(options.get("batch_size", 4) or 4)
        for start in range(0, len(windows), batch_size):
            chunk = windows[start : start + batch_size]
            batch = np.stack([item[3] for item in chunk])[:, None]
            outputs = self._session.run(None, {input_name: batch})
            values = dict(zip(output_names, outputs))

            for index, (d0, h0, w0, _) in enumerate(chunk):
                logits = np.clip(values["mask_logits"][index, 0], -50.0, 50.0)
                mask_prob = 1.0 / (1.0 + np.exp(-logits))
                tissue_prob = _softmax(values["tissue_logits"][index])
                # The attenuation head predicts the normalised HU.
                hu_grid = values["hu_map"][index, 0] * 1000.0 - 1000.0

                od0 = d0 // OUTPUT_FACTORS[0]
                oh0 = h0 // OUTPUT_FACTORS[1]
                ow0 = w0 // OUTPUT_FACTORS[2]
                sl = (
                    slice(od0, od0 + PATCH_SIZE[0] // OUTPUT_FACTORS[0]),
                    slice(oh0, oh0 + PATCH_SIZE[1] // OUTPUT_FACTORS[1]),
                    slice(ow0, ow0 + PATCH_SIZE[2] // OUTPUT_FACTORS[2]),
                )
                # The windows overlap, and a window whose centre misses the
                # lung says "background" for the lung voxels at its border.
                # Averaging would therefore erode the mask, so the lung
                # probability is fused with a maximum and the other heads
                # with a mean.
                np.maximum(mask_acc[sl], mask_prob, out=mask_acc[sl])
                tissue_acc[:, sl[0], sl[1], sl[2]] += tissue_prob
                hu_acc[sl] += hu_grid
                counts[sl] += 1.0

        counts[counts == 0] = 1.0
        return {
            "mask": mask_acc,
            "tissue": tissue_acc / counts,
            "hu": hu_acc / counts,
            "volume": volume,
        }

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        mask_prob = raw_output["mask"]
        tissue_prob = raw_output["tissue"]
        predicted_hu = raw_output["hu"]
        volume = raw_output["volume"]

        # The mask comes out on the (1, 2, 2) mm grid; bring it back to the
        # native 1 mm grid so the quantification runs on the real voxels.
        # The nearest-neighbour upsample is the right one here: one output
        # cell covers exactly 1 x 2 x 2 native voxels, and a linear
        # interpolation would erode the mask at every cell border.
        #
        # Before that, the probability map is cleaned up: the sliding
        # window sees the air around the patient, and one false-positive
        # window paints a whole 96 mm cube as lung.
        envelope = _patient_envelope(volume)
        pooled_hu = _pool_mean(volume)
        cleaned, cleanup = _clean_lung_mask(
            mask_prob,
            envelope,
            pooled_hu,
            threshold=float(options.get("mask_threshold", 0.5) or 0.5),
            min_component_ml=float(options.get("min_component_ml", 20.0) or 20.0),
            min_component_fraction=float(
                options.get("min_component_fraction", 0.15) or 0.15
            ),
        )
        lung = _upsample(cleaned.astype(np.float32), order=0) > 0.5
        lung_voxels = int(lung.sum())
        # The cleaned mask is written back so that the validation script
        # measures the same mask the plugin reports.
        raw_output["mask_clean"] = cleaned
        if lung_voxels == 0:
            return InferenceOutput(
                modality=self.metadata.name,
                success=False,
                error="no lung was detected in this scan",
                metadata={"model": self.model_key},
            )

        # The clinical classes are the standard HU bands applied to the
        # native voxels inside the predicted lung - exactly how LAV% and
        # GG% are defined.
        tissue = _tissue_from_hu(volume)
        tissue = np.where(lung, tissue, 0)

        # One voxel is 1 x 1 x 1 mm = 1 mm^3 = 0.001 ml.
        voxel_ml = 0.001
        lung_volume_ml = lung_voxels * voxel_ml

        counts = {}
        for index, name in enumerate(TISSUE_NAMES):
            class_mask = lung & (tissue == index + 1)
            count = int(class_mask.sum())
            counts[name] = {
                "voxels": count,
                "volume_ml": round(count * voxel_ml, 1),
                "percent_of_lung": round(100.0 * count / lung_voxels, 2),
            }

        emphysema = lung & (tissue == 2)
        ground_glass = lung & (tissue == 3)
        solid = lung & (tissue == 4)
        mean_hu = float(volume[lung].mean())

        lav_percent = 100.0 * float(emphysema.sum()) / lung_voxels
        gg_percent = 100.0 * float(ground_glass.sum()) / lung_voxels
        solid_percent = 100.0 * float(solid.sum()) / lung_voxels

        # The auxiliary head's own view of the parenchyma, for comparison.
        head_labels = tissue_prob.argmax(axis=0) + 1
        head_labels_full = _upsample(head_labels, order=0).astype(np.int64)
        head_counts = {
            name: round(
                100.0 * float((lung & (head_labels_full == index + 1)).sum()) / lung_voxels,
                2,
            )
            for index, name in enumerate(TISSUE_NAMES)
        }

        # The attenuation the model predicts, as a cross-check against the
        # thresholded measurement.
        model_lung = cleaned
        model_mean_hu = (
            float(predicted_hu[model_lung].mean()) if model_lung.any() else float("nan")
        )

        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "lung_volume_ml": round(lung_volume_ml, 1),
                "lav_percent": round(lav_percent, 2),
                "gg_percent": round(gg_percent, 2),
                "solid_percent": round(solid_percent, 2),
                "mean_hu": round(mean_hu, 1),
                "tissue_volumes": counts,
                "head_class_percent": head_counts,
                "model_mean_hu": round(model_mean_hu, 1),
                "severity": {
                    "emphysema": _emphysema_grade(lav_percent),
                    "ground_glass": _ground_glass_grade(gg_percent),
                },
                "clinical_note": (
                    "Quantitative CT analysis. LAV% is the volume fraction of the "
                    "lung below -950 HU; GG% the fraction between -700 and -250 HU. "
                    "Review against the original images before reporting."
                ),
            },
            metadata={
                "model": self.model_key,
                "voxel_size_mm": [1.0, 1.0, 1.0],
                "mask_cleanup": cleanup,
            },
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=0, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=0, keepdims=True)


def _emphysema_grade(lav_percent: float) -> str:
    if lav_percent < 1.0:
        return "none"
    if lav_percent < 5.0:
        return "mild"
    if lav_percent < 10.0:
        return "moderate"
    if lav_percent < 20.0:
        return "severe"
    return "very severe"


def _ground_glass_grade(gg_percent: float) -> str:
    if gg_percent < 5.0:
        return "none"
    if gg_percent < 20.0:
        return "mild"
    return "moderate"


def register_ct_quant_plugin(
    model_key: str = "ct_quant_v2",
    model_manager: Any = None,
) -> Optional[CTQuantPlugin]:
    """Register the CT quantitative plugin with the global registry."""
    from plugins.base import registry

    plugin = CTQuantPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
    logger.info("registered plugin: %s", plugin.metadata.name)
    return plugin
