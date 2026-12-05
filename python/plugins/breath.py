"""Breath sound classification.

The classifier is a small CNN over a log-mel spectrogram. It runs
through ONNX Runtime, so the sidecar does not need the torch runtime for
it - the whole audio front end is NumPy (see
:mod:`plugins.breath_audio`), and the spectrogram it produces is checked
against ``torchaudio`` in ``tests/test_breath_audio.py``.

**The model was trained on real recordings** - the SPRSound corpus of
paediatric respiratory sounds, with a split made by patient - but it
carries **no clinical validation**, and its performance on adults is
unknown. Its findings are not clinical. See ``MODEL_CARDS.md``.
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

#: A top probability below this is not a finding. With four classes
#: chance is 25 %, and a window whose classes all sit near a quarter is a
#: window the model could not separate.
CONFIDENCE_FLOOR = 0.50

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
                "or both using a CNN on log-mel spectrograms. The corpus was "
                "paediatric, so the performance on adults is unknown and the "
                "finding is not clinically validated."
            ),
            input_types=["audio/wav", "audio/x-wav", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=64,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["respiratory", "auscultation", "classification", "paediatric-corpus"],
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

    def _check_domain(self, input_data: InferenceInput) -> None:
        """Refuse an adult record: the corpus of the model is paediatric.

        The classifier was trained on SPRSound, a corpus of paediatric
        respiratory recordings. The chest wall of a child and the chest
        wall of an adult do not resonate alike, the respiratory rate of
        a child is not the respiratory rate of an adult, and the
        repository holds no adult recording that could show whether the
        model survives the difference. Running an adult recording
        through it would produce a number that looks like a finding and
        is not one.

        A record without an age is not refused: the app does not know
        the age, and the panel then says so in its note.
        """
        demographics = input_data.options.get("patient_demographics") or {}
        age = demographics.get("age")
        if age is None:
            return
        try:
            years = float(age)
        except (TypeError, ValueError):
            return
        if years >= 18:
            raise ValueError(
                "The breath classifier was trained on SPRSound, a corpus of "
                "paediatric respiratory recordings, and the repository holds no "
                f"adult recording that shows whether it generalises. This record "
                f"belongs to a {years:g}-year-old, so the panel refuses to run. "
                "Use the reference values of the spirometry and the clinical "
                "rules instead, or run the model on a paediatric record."
            )

    def preprocess(self, input_data: InferenceInput) -> Any:
        self._check_domain(input_data)
        source = input_data.data if input_data.data is not None else input_data.data_path
        if isinstance(source, (list, tuple)):
            # The live capture of the microphone sends the samples with
            # the request, so they arrive as a list of numbers.
            samples = np.asarray(source, dtype=np.float32).ravel()
            rate = int(input_data.options.get("sample_rate", SAMPLE_RATE))
            signal = resample(samples, rate, SAMPLE_RATE)
        elif isinstance(source, np.ndarray):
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

        # The age of the patient decides whether the corpus of the model
        # is the corpus of the patient. The record does not always hold
        # it, and then the domain was not checked.
        demographics = options.get("patient_demographics") or {}
        age = demographics.get("age")
        age_note = ""
        if age is None:
            age_note = (
                " The age of the patient is not in the record, so the panel could "
                "not check that the patient belongs to the paediatric population the "
                "corpus was drawn from."
            )

        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "prediction": BREATH_CLASS_NAMES[pred_idx],
                "probabilities": class_probs,
                "interpretation": interpretation,
                "class_names": BREATH_CLASS_NAMES,
                # The context of the finding travels with it. The
                # classifier was trained on SPRSound, a corpus of
                # **paediatric** respiratory recordings, with a split by
                # patient: its performance on adults is unknown and it is
                # not clinically validated. A panel that printed the
                # class and nothing else would present it as a finding
                # about an adult.
                "clinical_note": (
                    "The classifier was trained on the SPRSound corpus of "
                    "paediatric respiratory recordings, with a split by "
                    "patient. Its performance on adults is unknown, and its "
                    "finding is not clinically validated: it says which class the "
                    "network chose, not what is wrong with the patient."
                    + age_note
                ),
            },
            metadata={
                "model": self.model_key,
                "sample_rate": SAMPLE_RATE,
                "mel_bands": N_MELS,
            },
        )

    def _interpret(self, probs: Dict[str, float]) -> str:
        """Say what the model answered, and no more than that.

        The panel used to turn a class label into a differential
        diagnosis — *"crackles detected, consider CHF, pneumonia or
        fibrosis"* — and it printed it for any confidence at all. With
        four classes, a window whose probabilities all sit near 25 %
        carries no information, and the old text still named three
        diseases for it. The model was trained on a corpus of
        paediatric respiratory sounds and is not clinically validated
        (``MODEL_CARDS.md``), so the interpretation now states the class
        the model chose, its probability, and whether the choice means
        anything.
        """
        pred = max(probs, key=probs.get)
        confidence = probs[pred]

        if confidence < CONFIDENCE_FLOOR:
            return (
                f"The model could not separate the classes on this window: "
                f"the highest is '{pred}' at {confidence:.1%}, and every class "
                f"is close to a quarter. No finding."
            )

        labels = {
            "normal": "no adventitious sound class",
            "crackle": "crackles",
            "wheeze": "wheezes",
            "both": "both crackles and wheezes",
        }
        return (
            f"The model classified this window as {labels.get(pred, pred)} "
            f"({confidence:.1%})."
        )


# Register plugin
def register_breath_plugin(
    model_key: str = "breath_v1", model_manager: Any = None
) -> None:
    plugin = BreathPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
