"""Breath sound classification.

The classifier is a small CNN over a log-mel spectrogram. It runs
through ONNX Runtime, so the sidecar does not need the torch runtime for
it - the whole audio front end is NumPy (see
:mod:`plugins.breath_audio`), and the spectrogram it produces is checked
against ``torchaudio`` in ``tests/test_breath_audio.py``.

**The model was trained on synthetic waveforms.** It is shipped so that
the workstation can be exercised end to end; its findings are not
clinical. See ``MODEL_CARDS.md``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from plugins.base import (
    InferenceInput,
    InferenceOutput,
    ModalityMetadata,
    ModalityPlugin,
    registry,
)
from plugins.breath_audio import (
    N_MELS,
    SAMPLE_RATE,
    load_audio,
    log_mel_spectrogram,
    resample,
)
from plugins.legacy_specs import BREATH_CLASS_NAMES

logger = logging.getLogger(__name__)

__all__ = ["BreathPlugin", "register_breath_plugin"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


class BreathPlugin(ModalityPlugin):
    """Breath sound classification using a CNN on log-mel spectrograms."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "breath_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="breath",
            display_name="Breath Sound Analysis",
            version="1.0.0",
            description=(
                "Classifies respiratory sounds into normal, crackle, wheeze, "
                "or both using a CNN on log-mel spectrograms"
            ),
            input_types=["audio/wav", "audio/x-wav", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=64,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["respiratory", "auscultation", "classification", "icbhi"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is None:
            if self.model_manager is None:
                raise RuntimeError("no model manager configured for the breath plugin")
            self._session = self.model_manager.get(self.model_key)

    def unload_model(self) -> None:
        self._session = None

    # -- preprocessing ------------------------------------------------------

    def _load_audio(self, path: str) -> np.ndarray:
        """Load a recording and resample it to the training sample rate."""
        samples, rate = load_audio(path)
        return resample(samples, rate, SAMPLE_RATE)

    def preprocess(self, input_data: InferenceInput) -> Any:
        source = input_data.data if input_data.data is not None else input_data.data_path
        if isinstance(source, np.ndarray):
            samples = source.astype(np.float32).ravel()
            rate = int(input_data.options.get("sample_rate", SAMPLE_RATE))
            signal = resample(samples, rate, SAMPLE_RATE)
        else:
            path = str(source)
            suffix = Path(path).suffix.lower()
            if suffix == ".npy":
                samples = np.load(path).astype(np.float32).ravel()
                rate = int(input_data.options.get("sample_rate", SAMPLE_RATE))
                signal = resample(samples, rate, SAMPLE_RATE)
            elif suffix == ".wav":
                signal = self._load_audio(path)
            else:
                raise ValueError(f"unsupported breath input format: {suffix}")
        # [1, 64, frames] -> [1, 1, 64, frames]: the classifier was
        # trained on a single-channel spectrogram.
        return log_mel_spectrogram(signal)[np.newaxis, :, :, :]

    # -- inference ----------------------------------------------------------

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        input_name = self._session.get_inputs()[0].name
        logits = self._session.run(None, {input_name: np.asarray(preprocessed, dtype=np.float32)})[0]
        return {"logits": np.asarray(logits)[0]}

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        logits = raw_output["logits"]
        probs = _softmax(np.asarray(logits, dtype=np.float64))
        pred_idx = int(np.argmax(probs))

        # Per-class confidence
        class_probs = {name: float(prob) for name, prob in zip(BREATH_CLASS_NAMES, probs)}

        # Clinical interpretation
        interpretation = self._interpret(class_probs)

        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "prediction": BREATH_CLASS_NAMES[pred_idx],
                "probabilities": class_probs,
                "interpretation": interpretation,
                "class_names": BREATH_CLASS_NAMES,
            },
            metadata={
                "model": self.model_key,
                "sample_rate": SAMPLE_RATE,
                "mel_bands": N_MELS,
            },
        )

    def _interpret(self, probs: Dict[str, float]) -> str:
        """Generate clinical interpretation."""
        pred = max(probs, key=probs.get)
        confidence = probs[pred]

        interpretations = {
            "normal": "Breath sounds within normal limits. No adventitious sounds detected.",
            "crackle": f"Crackles detected (confidence: {confidence:.1%}). Suggests alveolar/interstitial pathology. Consider CHF, pneumonia, or fibrosis.",
            "wheeze": f"Wheezes detected (confidence: {confidence:.1%}). Indicates airway obstruction. Consider asthma, COPD, or bronchiolitis.",
            "both": f"Both crackles and wheezes detected (confidence: {confidence:.1%}). Mixed obstructive and restrictive pattern. Urgent evaluation recommended.",
        }
        return interpretations.get(pred, "Unable to interpret")


# Register plugin
def register_breath_plugin(
    model_key: str = "breath_v1", model_manager: Any = None
) -> None:
    plugin = BreathPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
