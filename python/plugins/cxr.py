"""Chest X-ray analysis.

Two networks run over the same radiograph: a DenseNet-121 classifier
for the fourteen CheXNet-style pathology classes, and a MobileNetV3
U-Net that delineates the lungs, the heart and the trachea. Both are
served as ONNX graphs through ONNX Runtime.

**Both models were trained on synthetic radiographs.** They are shipped
so that the workstation can be exercised end to end; their findings are
not clinical. See ``MODEL_CARDS.md``.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from plugins.base import (
    InferenceInput,
    InferenceOutput,
    ModalityMetadata,
    ModalityPlugin,
    registry,
)
from plugins.legacy_specs import CHEXNET_PATHOLOGIES, LUNG_CLASSES

logger = logging.getLogger(__name__)

__all__ = ["CXRPlugin", "register_cxr_plugin"]

#: The resolution both networks expect.
IMAGE_SIZE = 512


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=axis, keepdims=True)


class CXRPlugin(ModalityPlugin):
    """Chest X-ray analysis: classification + segmentation + measurements."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(
        self,
        classifier_key: str = "cxr_classifier_v1",
        segmenter_key: str = "cxr_segmenter_v1",
        model_manager: Any = None,
    ):
        self.classifier_key = classifier_key
        self.segmenter_key = segmenter_key
        self.model_manager = model_manager
        self._classifier = None
        self._segmenter = None
        self._last_image: Optional[np.ndarray] = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="cxr",
            display_name="Chest X-Ray Analysis",
            version="1.0.0",
            description=(
                "Pathology classification (14 CheXNet labels) and lung/heart "
                "segmentation, and the cardiothoracic ratio when both lungs "
                "were segmented. Both models were trained on synthetic "
                "radiographs and have never seen a patient."
            ),
            input_types=["image/dicom", "image/png", "image/jpeg"],
            output_types=["application/json", "image/png"],
            gpu_memory_mb=768,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["radiology", "chest-xray", "classification", "segmentation", "synthetic-training-data"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._classifier is None:
            if self.model_manager is None:
                raise RuntimeError("no model manager configured for the cxr plugin")
            self._classifier = self.model_manager.get(self.classifier_key)
        if self._segmenter is None:
            self._segmenter = self.model_manager.get(self.segmenter_key)

    def unload_model(self) -> None:
        self._classifier = None
        self._segmenter = None
        self._last_image = None

    # -- preprocessing ------------------------------------------------------

    def _load_image(self, path: str) -> np.ndarray:
        """Load DICOM, PNG or JPEG and convert to a [3, 512, 512] array.

        The chain is the training transform of this model, step for step
        (``python/train_cxr.py``):

        1. read the radiograph as **8-bit grey** - a DICOM is min/max
           normalised and quantised to uint8, a PNG or JPEG is already
           uint8;
        2. resize it to 512 x 512 with ``cv2.INTER_LINEAR``, which is what
           ``albumentations.A.Resize`` does by default - and it runs on the
           uint8 image, so the result is rounded back to 8 bit;
        3. replicate the grey channel three times and scale it to [0, 1].

        The runtime used to resize a float array with ``cv2.INTER_AREA``:
        a different operator (it averages the source window instead of
        interpolating between the pixels) on a different dtype (no
        rounding), so the network was shown something the corpus never
        contained.
        """
        path = Path(path)
        if path.suffix.lower() in [".dcm", ".dicom"]:
            import pydicom

            ds = pydicom.dcmread(path)
            img = ds.pixel_array.astype(np.float32)
            # Normalize DICOM and quantise it, exactly as the trainer does
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            img = (img * 255).astype(np.uint8)
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"could not read the radiograph: {path}")

        # Resize to 512x512 on the uint8 image
        img = cv2.resize(
            img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
        )
        # imagenet-style backbones expect 3 channels; replicate grayscale
        img = np.repeat(
            img.astype(np.float32)[np.newaxis, ...], 3, axis=0
        ) / 255.0
        return np.ascontiguousarray(img)

    def preprocess(self, input_data: InferenceInput) -> Any:
        img = self._load_image(input_data.data_path)
        # stash the windowed render (pre-normalization, [3,512,512] float 0..1 grayscale)
        # so postprocess can hand the frontend the actual radiograph for the 3D viewer
        self._last_image = img[0, 0].copy()
        # The same normalisation the torch plugin used: scale to 0..1 if it
        # is not already, then apply the ImageNet channel statistics.
        if img.max() > 1.0:
            img = img / 255.0
        img = (img - 0.485) / 0.229
        return img[np.newaxis, ...]

    # -- inference ----------------------------------------------------------

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._classifier is None or self._segmenter is None:
            self.load_model()
        batch = np.asarray(preprocessed, dtype=np.float32)

        cls_input = self._classifier.get_inputs()[0].name
        cls_logits = self._classifier.run(None, {cls_input: batch})[0]

        seg_input = self._segmenter.get_inputs()[0].name
        seg_logits = self._segmenter.run(None, {seg_input: batch})[0]

        return {
            "classification": _sigmoid(np.asarray(cls_logits, dtype=np.float64)[0]),
            "segmentation": _softmax(np.asarray(seg_logits, dtype=np.float64)[0], axis=0),
        }

    def _compute_measurements(self, seg_mask: np.ndarray) -> Tuple[Dict[str, float], List[str]]:
        """Compute the cardiothoracic ratio and the lung areas.

        The cardiothoracic ratio is the width of the heart over the width
        of the **thorax**, and the thorax is the two lungs together. So
        the ratio is only computable when **both** lungs were
        segmented: with one lung missing, the denominator is the width
        of the other one alone and the "ratio" says nothing about the
        patient. In that case the ratio is **absent** and the reason is
        returned with the measurements - a number that cannot be
        measured is not a zero.

        The area of a lung that was not segmented is absent for the same
        reason: "the right lung has an area of 0 pixels" is a statement
        about the mask, not about the lung of the patient.
        """
        measurements: Dict[str, float] = {}
        warnings: List[str] = []

        # Cardiothoracic ratio (CTR)
        heart_mask = (seg_mask == 3).astype(np.uint8)  # heart class
        left_lung = (seg_mask == 1).astype(np.uint8)
        right_lung = (seg_mask == 2).astype(np.uint8)

        left_area = float(left_lung.sum())
        right_area = float(right_lung.sum())
        heart_area = float(heart_mask.sum())

        missing = []
        if left_area <= 0:
            missing.append("left")
        if right_area <= 0:
            missing.append("right")

        if missing:
            for side in missing:
                warnings.append(
                    f"the {side} lung was not segmented on this radiograph, so "
                    "its area is not reported"
                )

        if heart_area > 0:
            heart_contours, _ = cv2.findContours(
                heart_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            lung_contours, _ = cv2.findContours(
                (left_lung | right_lung).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            if missing and lung_contours:
                # The thorax cannot be delineated without both lungs.
                warnings.append(
                    "the cardiothoracic ratio is not reported: the "
                    f"{' and '.join(missing)} lung was not segmented, so the "
                    "width of the thorax is not measurable"
                )
            elif heart_contours and lung_contours:
                heart_cnt = max(heart_contours, key=cv2.contourArea)
                heart_bbox = cv2.boundingRect(heart_cnt)
                heart_width = heart_bbox[2]

                lung_cnt = max(lung_contours, key=cv2.contourArea)
                lung_bbox = cv2.boundingRect(lung_cnt)
                lung_width = lung_bbox[2]

                if lung_width > 0:
                    measurements["cardiothoracic_ratio"] = heart_width / lung_width

        # Lung areas - only the lungs that were segmented.
        if left_area > 0:
            measurements["left_lung_area_px"] = left_area
        if right_area > 0:
            measurements["right_lung_area_px"] = right_area
        if heart_area > 0:
            measurements["heart_area_px"] = heart_area

        return measurements, warnings

    def postprocess(self, raw_output: Dict[str, Any], options: Dict[str, Any]) -> InferenceOutput:
        cls_probs = raw_output["classification"]
        seg_probs = raw_output["segmentation"]
        seg_mask = np.argmax(seg_probs, axis=0).astype(np.uint8)

        # Classification results
        pathology_probs = {
            name: float(prob) for name, prob in zip(CHEXNET_PATHOLOGIES, cls_probs)
        }
        positive_pathologies = [
            name for name, prob in pathology_probs.items() if prob > 0.5
        ]

        # Measurements
        measurements, warnings = self._compute_measurements(seg_mask)

        # Segmentation visualization (encode as base64 for frontend)
        seg_vis = self._create_segmentation_overlay(seg_mask)
        _, buffer = cv2.imencode(".png", seg_vis)
        seg_b64 = base64.b64encode(buffer).decode("utf-8")

        # Original radiograph (downsampled to 256x256) for the 3D viewer
        xray_b64 = None
        if self._last_image is not None:
            try:
                vis = np.clip(self._last_image, 0.0, 1.0)
                vis = (vis * 255.0).astype(np.uint8)
                vis = cv2.resize(vis, (256, 256), interpolation=cv2.INTER_AREA)
                ok, xray_buffer = cv2.imencode(".png", vis)
                if ok:
                    xray_b64 = base64.b64encode(xray_buffer).decode("utf-8")
            except Exception as e:
                logger.warning(f"Could not encode xray image for 3D viewer: {e}")

        # Segmentation mask (grayscale class IDs) for 3D lung meshes
        mask_vis = seg_mask.astype(np.uint8)  # 0=bg, 1=left_lung, 2=right_lung, 3=heart, 4=trachea
        _, mask_buffer = cv2.imencode(".png", mask_vis)
        mask_b64 = base64.b64encode(mask_buffer).decode("utf-8")

        results = {
            "pathologies": pathology_probs,
            "positive_findings": positive_pathologies,
            "measurements": measurements,
            "segmentation_classes": LUNG_CLASSES,
            "segmentation_overlay": f"data:image/png;base64,{seg_b64}",
            "segmentation_mask": f"data:image/png;base64,{mask_b64}",
            # The note travels with the answer, because the answer is a
            # number that would otherwise read like a reading of the
            # film. Both networks were trained on synthetic radiographs
            # and have never seen a real patient, so their findings and
            # their measurements are what the networks make of the image
            # — not what a radiologist would make of it.
            "clinical_note": (
                "Both chest X-ray models were trained on synthetic "
                "radiographs and have never seen a real patient. The "
                "findings and the measurements are what the networks make "
                "of the image, not a reading of it: they exercise the "
                "workstation and they are not clinical. The radiologist "
                "still reads the film."
            ),
        }
        if xray_b64:
            results["xray_image"] = f"data:image/png;base64,{xray_b64}"
        if warnings:
            results["warnings"] = warnings

        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results=results,
            metadata={
                "classifier": self.classifier_key,
                "segmenter": self.segmenter_key,
                "input_resolution": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
            },
        )

    def _create_segmentation_overlay(self, seg_mask: np.ndarray) -> np.ndarray:
        """Create RGB visualization of segmentation."""
        colors = {
            0: [0, 0, 0],        # background
            1: [0, 255, 0],      # left lung - green
            2: [0, 200, 0],      # right lung - dark green
            3: [255, 0, 0],      # heart - red
            4: [255, 255, 0],    # trachea - yellow
        }
        vis = np.zeros((seg_mask.shape[0], seg_mask.shape[1], 3), dtype=np.uint8)
        for cls, color in colors.items():
            vis[seg_mask == cls] = color
        return vis


def register_cxr_plugin(
    classifier_key: str = "cxr_classifier_v1",
    segmenter_key: str = "cxr_segmenter_v1",
    model_manager: Any = None,
) -> None:
    plugin = CXRPlugin(
        classifier_key=classifier_key,
        segmenter_key=segmenter_key,
        model_manager=model_manager,
    )
    registry.register(plugin)
