"""The shipped breath model has to answer with a real answer.

The first shipped breath model was trained on raw decibel spectrograms
and served spectrograms whose dynamic range had been normalised onto
``[0, 1]``. The model was therefore asked a question it had never been
asked, and it answered every recording with a flat distribution:
``[0.26, 0.25, 0.24, 0.25]`` for normal, crackle, wheeze and both,
whatever the recording was.

Nothing in the test suite noticed, because every assertion about the
breath model was about the *shape* of the answer - the keys, the
classes, the envelope - and a flat distribution has the right shape.
These tests are about the answer itself:

* the model separates two recordings that are plainly different,
* it is not flat,
* the model it ships is the one that was trained on the real corpus,
  and the sidecar says so.

The front end is held to the training pipeline by
``tests/test_breath_audio.py``; this file is about the graph that
consumes it.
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

from plugins.breath_audio import (  # noqa: E402
    N_MELS,
    SAMPLE_RATE,
    log_mel_spectrogram,
)

CLASS_NAMES = ["normal", "crackle", "wheeze", "both"]
MODEL_PATH = REPO_ROOT / "python" / "models" / "breath_v1.onnx"
METADATA_PATH = REPO_ROOT / "python" / "models" / "breath_v1.json"


@pytest.fixture(scope="module")
def session():
    onnxruntime = pytest.importorskip(
        "onnxruntime", reason="onnxruntime is needed to run the shipped model"
    )
    if not MODEL_PATH.exists():
        pytest.skip(f"the shipped model is not installed at {MODEL_PATH}")
    return onnxruntime.InferenceSession(
        str(MODEL_PATH), providers=["CPUExecutionProvider"]
    )


def _probabilities(session, samples: np.ndarray) -> np.ndarray:
    """The class probabilities of one recording."""
    spectrogram = log_mel_spectrogram(samples)
    assert spectrogram.shape[0] == 1
    assert spectrogram.shape[1] == N_MELS
    name = session.get_inputs()[0].name
    logits = session.run(None, {name: spectrogram[None].astype(np.float32)})[0][0]
    shifted = np.asarray(logits, dtype=np.float64) - np.max(logits)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum()


def _breathing_sound(seed: int, seconds: float = 1.28) -> np.ndarray:
    """A recording that sounds like breathing: a low band of noise."""
    rng = np.random.default_rng(seed)
    length = int(SAMPLE_RATE * seconds)
    time = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    # A slow envelope over a band of noise: the shape of breath sounds.
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * time)
    noise = rng.normal(0.0, 1.0, length).astype(np.float32)
    # A crude low-pass: the noise of a lung sound is not white.
    kernel = np.ones(24, dtype=np.float32) / 24.0
    filtered = np.convolve(noise, kernel, mode="same")
    return (0.35 * filtered * envelope).astype(np.float32)


def _harsh_sound(seed: int, seconds: float = 1.28) -> np.ndarray:
    """A recording that does not sound like breathing: a loud high tone."""
    rng = np.random.default_rng(seed)
    length = int(SAMPLE_RATE * seconds)
    time = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    tone = 0.6 * np.sin(2 * np.pi * 3200.0 * time)
    crackle = rng.normal(0.0, 0.5, length).astype(np.float32)
    return (tone + crackle).astype(np.float32)


def test_the_model_answers_with_a_confidence_and_not_with_a_flat_distribution(session):
    """A flat distribution is what a model says when it has not been
    asked the question it was trained on. The shipped model must not be
    in that state.
    """
    probabilities = _probabilities(session, _breathing_sound(11))

    assert probabilities.shape == (4,)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0)
    assert abs(float(probabilities.sum()) - 1.0) < 1e-6

    # The answer has to commit to something. The old model answered
    # [0.26, 0.25, 0.24, 0.25] for everything, which is a maximum of
    # 0.26.
    assert float(probabilities.max()) > 0.5, (
        f"the model is not confident about anything: {probabilities}"
    )


def test_the_model_separates_two_recordings_that_are_different(session):
    """Two recordings that do not sound alike must not get the same answer."""
    breathing = _probabilities(session, _breathing_sound(21))
    harsh = _probabilities(session, _harsh_sound(22))

    assert not np.allclose(breathing, harsh, atol=0.02), (
        f"the model answers the same for two different recordings: "
        f"{breathing} and {harsh}"
    )


def test_the_model_is_the_one_that_was_trained_on_the_real_corpus():
    """The sidecar has to say where its model came from.

    The shipped breath model used to be the legacy one, trained on
    synthetic waveforms generated in-house. The sidecar must not claim
    a real corpus for a synthetic model, and it must not hide that the
    real model has no clinical validation.
    """
    import json

    assert METADATA_PATH.exists(), f"no metadata sidecar at {METADATA_PATH}"
    metadata = json.loads(METADATA_PATH.read_text())

    training = metadata.get("training", {})
    dataset = str(training.get("dataset", ""))
    assert "SPRSound" in dataset, (
        f"the shipped breath model says it was trained on {dataset!r}"
    )
    assert training.get("license") == "CC BY 4.0"

    # The split has to be by patient, and the model card has to say so.
    assert "by patient" in str(training.get("split", ""))

    # And the honest answer about clinical validation has to be there.
    validation = metadata.get("clinical_validation", {})
    assert validation.get("validated") is False
    assert validation.get("reason")


def test_the_limitations_of_the_model_are_stated():
    """A model that does not know a class has to say so."""
    import json

    metadata = json.loads(METADATA_PATH.read_text())
    limitations = " ".join(metadata.get("limitations", []))
    assert "both" in limitations
    # The class the model cannot learn has to be named in the
    # limitations, not only in the metrics.
    assert "not learnable" in limitations or "not recognised" in limitations


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
