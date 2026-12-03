"""Sidecar inference plugin for the sleep staging model.

Two input modes are supported:

``epoch``
    A single 30 s epoch stored as a ``.npy`` array of shape ``[3, 3000]``
    (EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG at 100 Hz, already z-scored).
    The plugin returns the stage and its probability.

``night``
    A whole PSG recording in EDF format. The plugin cuts the night into
    30 s epochs, runs the model over every epoch and returns the full
    hypnogram together with the summary a sleep report contains: total
    sleep time, sleep efficiency and the stage distribution.

Inference runs through ONNX Runtime (CUDA execution provider when available,
CPU otherwise); the model is loaded lazily by the shared ``ModelManager``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from plugins.base import InferenceInput, InferenceOutput, ModalityMetadata, ModalityPlugin

logger = logging.getLogger(__name__)

__all__ = ["SleepStagingPlugin", "register_sleep_staging_plugin"]

STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]
STAGE_LABELS = {
    "W": "Wake",
    "N1": "N1 (light sleep)",
    "N2": "N2 (deep sleep)",
    "N3": "N3 (slow-wave sleep)",
    "REM": "REM sleep",
}
CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
SAMPLE_RATE = 100
EPOCH_SECONDS = 30
EPOCH_SAMPLES = SAMPLE_RATE * EPOCH_SECONDS
CLIP_SIGMA = 5.0


def read_edf_epochs(path: str) -> np.ndarray:
    """Read a PSG recording and return ``[epochs, 3, 3000]`` standardised epochs.

    Each channel is z-scored with the statistics of the whole recording, the
    same normalisation the model was trained on.
    """
    import pyedflib

    reader = pyedflib.EdfReader(path)
    try:
        labels = reader.getSignalLabels()
        signals = []
        for wanted in CHANNELS:
            index = None
            for i, label in enumerate(labels):
                if label.strip().lower() == wanted.strip().lower():
                    index = i
                    break
            if index is None:
                raise KeyError(f"channel {wanted!r} missing in {Path(path).name}")
            fs = float(reader.getSampleFrequency(index))
            if abs(fs - SAMPLE_RATE) > 1e-6:
                raise ValueError(f"unexpected sample rate {fs} for {wanted}")
            signals.append(reader.readSignal(index).astype(np.float32))
    finally:
        reader.close()

    length = min(len(s) for s in signals)
    volume = np.stack([s[:length] for s in signals])

    # Per-recording z-score, clipped.
    for c in range(volume.shape[0]):
        channel = volume[c]
        finite = channel[np.isfinite(channel)]
        mean = float(finite.mean()) if finite.size else 0.0
        std = float(finite.std()) if finite.size else 1.0
        if std < 1e-6:
            std = 1.0
        volume[c] = np.clip((channel - mean) / std, -CLIP_SIGMA, CLIP_SIGMA)

    n_epochs = volume.shape[1] // EPOCH_SAMPLES
    trimmed = volume[:, : n_epochs * EPOCH_SAMPLES]
    return trimmed.reshape(volume.shape[0], n_epochs, EPOCH_SAMPLES).transpose(1, 0, 2)


def summarise(stages: List[str]) -> Dict[str, Any]:
    """Sleep-report summary from a sequence of stage labels.

    A recording without a single epoch has no share to report: the
    efficiency of a night that was not recorded is not 0 %, it is
    absent.  The shares of the stages of a recording that **was** made
    are 0 % for a stage that did not occur - that is a true zero.
    """
    counts = {stage: stages.count(stage) for stage in STAGE_NAMES}
    total = len(stages)
    asleep = total - counts["W"]
    minutes = {stage: counts[stage] * EPOCH_SECONDS / 60.0 for stage in STAGE_NAMES}
    return {
        "epochs": total,
        "total_recording_minutes": round(total * EPOCH_SECONDS / 60.0, 1),
        "total_sleep_time_minutes": round(asleep * EPOCH_SECONDS / 60.0, 1),
        "sleep_efficiency_percent": (
            round(100.0 * asleep / total, 1) if total else None
        ),
        "stage_minutes": {stage: round(minutes[stage], 1) for stage in STAGE_NAMES},
        "stage_percent": {
            stage: round(100.0 * counts[stage] / total, 1) if total else None
            for stage in STAGE_NAMES
        },
    }


class SleepStagingPlugin(ModalityPlugin):
    """AASM five-stage sleep staging from a PSG epoch or a whole night."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "sleep_staging_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="sleep_staging",
            display_name="Sleep Staging",
            version="1.0",
            description=(
                "Classifies a 30 s polysomnography epoch into the five AASM "
                "stages (Wake, N1, N2, N3, REM) or scores a whole night from "
                "an EDF recording."
            ),
            input_types=["application/x-edf", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=512,
            supported_devices=["cuda", "cpu"],
            tags=["sleep", "psg", "aasm"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is not None:
            return
        if self.model_manager is not None:
            self._session = self.model_manager.get(self.model_key)
            return
        raise RuntimeError(f"model {self.model_key} is not registered in the model manager")

    def unload_model(self) -> None:
        self._session = None

    def preprocess(self, input_data: InferenceInput) -> Any:
        source = input_data.data if input_data.data is not None else input_data.data_path
        if isinstance(source, np.ndarray):
            array = source.astype(np.float32)
            if array.ndim == 1:
                array = array[None, :]
            if array.shape[0] != len(CHANNELS):
                raise ValueError(f"expected {len(CHANNELS)} channels, got {array.shape[0]}")
            return array[None, ...]

        path = str(source)
        suffix = Path(path).suffix.lower()
        if suffix == ".npy":
            array = np.load(path).astype(np.float32)
            if array.ndim == 1:
                array = array[None, :]
            if array.shape[0] != len(CHANNELS):
                raise ValueError(
                    f"expected {len(CHANNELS)} channels, got {array.shape[0]}"
                )
            return array[None, ...]
        if suffix in (".edf", ".bdf"):
            return read_edf_epochs(path)
        raise ValueError(f"unsupported sleep input format: {suffix}")

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        input_name = self._session.get_inputs()[0].name
        outputs = []
        batch = 64
        for start in range(0, len(preprocessed), batch):
            chunk = np.ascontiguousarray(preprocessed[start : start + batch], dtype=np.float32)
            outputs.extend(self._session.run(None, {input_name: chunk})[0])
        return np.asarray(outputs)

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        logits = np.asarray(raw_output)
        if logits.ndim == 1:
            logits = logits[None, :]
        exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
        predictions = probabilities.argmax(axis=1)
        stages = [STAGE_NAMES[int(p)] for p in predictions]

        results: Dict[str, Any] = {
            "stages": stages,
            "stage_names": STAGE_NAMES,
            "summary": summarise(stages),
        }
        if len(stages) == 1:
            index = int(predictions[0])
            results.update(
                {
                    "stage": STAGE_NAMES[index],
                    "stage_label": STAGE_LABELS[STAGE_NAMES[index]],
                    "confidence": float(probabilities[0, index]),
                    "probabilities": {
                        name: float(p) for name, p in zip(STAGE_NAMES, probabilities[0])
                    },
                }
            )
        results["clinical_note"] = (
            "Automated AASM staging from a single channel set. Confirm against "
            "the full polysomnogram before clinical use."
        )
        # The AHI is **not** in the answer, and the reason is written
        # down: the model stages the epochs of the recording, and the
        # respiratory events (the apnoeas and the hypopnoeas) are not
        # part of the input. A number for the AHI would have to come
        # from annotated events - a model that made one up would be
        # making a clinical measurement.
        results["ahi"] = None
        results["ahi_reason"] = (
            "not available: the model stages the epochs of the recording, "
            "and the respiratory events are not part of the input. The AHI "
            "has to come from annotated events."
        )
        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results=results,
            metadata={"model": self.model_key},
        )


def register_sleep_staging_plugin(
    model_key: str = "sleep_staging_v1",
    model_manager: Any = None,
) -> Optional[SleepStagingPlugin]:
    """Register the sleep staging plugin with the global registry."""
    from plugins.base import registry

    plugin = SleepStagingPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
    logger.info("registered plugin: %s", plugin.metadata.name)
    return plugin
