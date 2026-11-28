"""Sidecar inference plugin for the CT emphysema model.

Wraps the exported ONNX model in the standard Stethos plugin interface so the
desktop app can call it like every other modality. Inference runs through
ONNX Runtime (CUDA execution provider when available, CPU otherwise) and the
model is loaded lazily by the shared :class:`ModelManager`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from plugins.base import InferenceInput, InferenceOutput, ModalityMetadata, ModalityPlugin

logger = logging.getLogger(__name__)

__all__ = ["CTEmphysemaPlugin", "register_ct_emphysema_plugin"]

PATTERN_NAMES = ["normal", "centrilobular", "paraseptal", "panlobular"]
LUNG_WINDOW = (-1000.0, -400.0)
OUT_OF_FOV = -3024
INPUT_SIZE = 224


def load_slice(path: str) -> np.ndarray:
    """Load a single axial CT slice as float32 HU values."""
    suffix = Path(path).suffix.lower()
    if suffix in (".tif", ".tiff"):
        import tifffile

        volume = tifffile.imread(path)
    elif suffix == ".npy":
        volume = np.load(path)
    elif suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        from PIL import Image

        volume = np.asarray(Image.open(path))
    elif suffix == ".dcm":
        import pydicom

        volume = pydicom.dcmread(path).pixel_array
    else:
        raise ValueError(f"unsupported CT slice format: {suffix}")

    volume = np.asarray(volume)
    if volume.ndim > 2:
        # Take the largest axial slice of a small volume.
        volume = volume[volume.shape[0] // 2]
    return volume.astype(np.float32)


def preprocess_slice(volume: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Apply the lung window, crop the padding and resize to the model input."""
    hu = volume.astype(np.float32)
    hu[hu <= OUT_OF_FOV] = -1000.0
    hu = np.clip(hu, -1024.0, 1976.0)

    body = hu > (OUT_OF_FOV + 1)
    if body.any():
        rows = np.where(body.any(axis=1))[0]
        cols = np.where(body.any(axis=0))[0]
        margin = 8
        r0 = max(0, rows[0] - margin)
        r1 = min(hu.shape[0], rows[-1] + margin + 1)
        c0 = max(0, cols[0] - margin)
        c1 = min(hu.shape[1], cols[-1] + margin + 1)
        hu = hu[r0:r1, c0:c1]

    try:
        from skimage.transform import resize

        hu = resize(
            hu,
            (size, size),
            order=1,
            mode="edge",
            anti_aliasing=True,
            preserve_range=True,
        )
    except ImportError:
        import torch
        import torch.nn.functional as F

        tensor = torch.from_numpy(hu)[None, None]
        hu = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()

    lo, hi = LUNG_WINDOW
    scaled = np.clip((hu - lo) / (hi - lo), 0.0, 1.0)
    return scaled.astype(np.float32)[None, None, :, :]


class CTEmphysemaPlugin(ModalityPlugin):
    """Emphysema subtype and severity from a single HRCT slice."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "ct_emphysema_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="ct_emphysema",
            display_name="CT Emphysema Analysis",
            version="1.0",
            description=(
                "Classifies the dominant emphysema pattern of an HRCT slice "
                "(normal, centrilobular, paraseptal, panlobular) and grades the "
                "severity from 0 (none) to 5 (very severe)."
            ),
            input_types=["image/tiff", "image/png", "application/dicom", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=1536,
            supported_devices=["cuda", "cpu"],
            tags=["ct", "copd", "quantitative"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is not None:
            return
        if self.model_manager is not None:
            self._session = self.model_manager.get(self.model_key)
            return
        import onnxruntime as ort

        raise RuntimeError(
            f"model {self.model_key} is not registered in the model manager"
        )

    def unload_model(self) -> None:
        self._session = None

    def preprocess(self, input_data: InferenceInput) -> Any:
        volume = load_slice(input_data.data_path)
        return preprocess_slice(volume, INPUT_SIZE)

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: preprocessed.astype(np.float32)})
        return outputs

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        logits, severity = raw_output[0], raw_output[1]
        probs = np.exp(logits[0] - logits[0].max())
        probs = probs / probs.sum()
        top = int(np.argmax(probs))
        severity_value = float(np.clip(np.asarray(severity).reshape(-1)[0], 0.0, 5.0))
        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "pattern": PATTERN_NAMES[top],
                "pattern_index": top,
                "probabilities": {name: float(p) for name, p in zip(PATTERN_NAMES, probs)},
                "confidence": float(probs[top]),
                "severity": severity_value,
                "severity_label": _severity_label(severity_value),
                "clinical_note": (
                    "Slice-level assessment of the dominant emphysema pattern. "
                    "Confirm on the full thin-section series and correlate with PFT."
                ),
            },
            metadata={"model": self.model_key},
        )


def _severity_label(value: float) -> str:
    if value < 0.5:
        return "none"
    if value < 1.5:
        return "minimal"
    if value < 2.5:
        return "mild"
    if value < 3.5:
        return "moderate"
    if value < 4.5:
        return "severe"
    return "very severe"


def register_ct_emphysema_plugin(
    model_key: str = "ct_emphysema_v1",
    model_manager: Any = None,
) -> Optional[CTEmphysemaPlugin]:
    """Register the CT emphysema plugin with the global registry."""
    from plugins.base import registry

    plugin = CTEmphysemaPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
    logger.info("registered plugin: %s", plugin.metadata.name)
    return plugin
