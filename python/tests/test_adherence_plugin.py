"""End-to-end tests for the inhaler adherence sidecar plugin.

The ONNX backed tests are skipped when the models are not installed, so the
suite stays green on a fresh clone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.adherence.audio import (  # noqa: E402
    N_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    WINDOW_SECONDS,
    amplitude_envelope,
    envelope_features,
    load_audio,
    log_mel,
)
from plugins.adherence.model import EVENT_NAMES  # noqa: E402
from plugins.adherence.plugin import (  # noqa: E402
    DOSE_WINDOW_SECONDS,
    HOP_SECONDS,
    MIN_EVENT_SECONDS,
    AdherencePlugin,
    register_adherence_plugin,
)
from plugins.base.model_manager import ModelManager  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "adherence_v1.onnx"
TECHNIQUE_ONNX_PATH = MODEL_DIR / "adherence_technique_v1.onnx"
CORPUS_DIR = REPO_ROOT / "data" / "processed" / "adherence"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="adherence_v1.onnx is not installed"
)
requires_technique = pytest.mark.skipif(
    not TECHNIQUE_ONNX_PATH.exists(), reason="adherence_technique_v1.onnx is not installed"
)
requires_corpus = pytest.mark.skipif(
    not (CORPUS_DIR / "events" / "test_index.json").exists(),
    reason="the adherence corpus has not been prepared",
)


def _plugin(**kwargs) -> AdherencePlugin:
    manager = ModelManager(MODEL_DIR)
    return AdherencePlugin(model_manager=manager, **kwargs)


# -- audio front end --------------------------------------------------------


def test_log_mel_shape_and_range():
    signal = np.random.RandomState(0).randn(SAMPLE_RATE).astype(np.float32) * 0.1
    mel = log_mel(signal)
    assert mel.shape == (N_MELS, N_FRAMES)
    assert mel.dtype == np.float32
    assert 0.0 <= float(mel.min()) and float(mel.max()) <= 1.0


def test_log_mel_is_amplitude_invariant():
    """The representation is peak-normalised, so the gain of the recording
    must not change it (the device gain is handled by the calibration)."""
    signal = np.random.RandomState(1).randn(SAMPLE_RATE).astype(np.float32) * 0.1
    quiet = log_mel(signal)
    loud = log_mel(signal * 0.01)
    assert np.allclose(quiet, loud, atol=1e-4)


def test_envelope_features_dimension_and_peak():
    envelope = np.abs(np.sin(np.linspace(0, 20, SAMPLE_RATE))).astype(np.float32)
    features = envelope_features(envelope)
    assert features.shape == (65,)
    assert np.isfinite(features).all()
    # The first entry is the logarithm of the envelope peak.
    assert features[0] == pytest.approx(float(np.log(envelope.max())), rel=1e-5)
    # The shape part is normalised by the peak.
    assert float(features[1:].max()) == pytest.approx(1.0, abs=1e-3)


def test_amplitude_envelope_smooths():
    signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
    signal[8000:16000] = 1.0
    envelope = amplitude_envelope(signal)
    assert envelope.shape == signal.shape
    assert envelope.max() > 0.5
    assert np.isfinite(envelope).all()


def test_load_audio_reads_a_wav_file(tmp_path):
    import wave

    path = tmp_path / "tone.wav"
    samples = (np.sin(np.linspace(0, 100, 8000)) * 10000).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(samples.tobytes())

    data, rate = load_audio(path)
    assert rate == 8000
    assert data.shape == (8000,)
    assert data.dtype == np.float32
    assert float(np.abs(data).max()) <= 1.0


# -- plugin behaviour --------------------------------------------------------


@requires_model
def test_plugin_rejects_an_unknown_format():
    from plugins.base import InferenceInput

    plugin = _plugin()
    with pytest.raises(ValueError):
        plugin.preprocess(InferenceInput(modality="adherence", data_path="session.mp3"))


@requires_model
def test_plugin_reports_a_too_short_recording():
    from plugins.base import InferenceInput

    plugin = _plugin()
    plugin.load_model()
    signal = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
    output = plugin.run_inference(
        InferenceInput(modality="adherence", data_path="memory", data=signal)
    )
    assert output.success is False
    assert "short" in (output.error or "")


@requires_model
def test_plugin_scores_a_synthetic_session():
    """A synthetic session with a click and a noisy inhalation must at
    least produce a well-formed report."""
    from plugins.base import InferenceInput

    plugin = _plugin()
    plugin.load_model()

    rng = np.random.RandomState(3)
    signal = np.zeros(SAMPLE_RATE * 8, dtype=np.float32)
    signal += rng.randn(signal.size).astype(np.float32) * 0.001
    # a click at 1 s (inhaler actuation) and a noise burst at 2 s (inhalation)
    signal[SAMPLE_RATE : SAMPLE_RATE + 64] += 0.8
    signal[2 * SAMPLE_RATE : 3 * SAMPLE_RATE] += (
        rng.randn(SAMPLE_RATE).astype(np.float32) * 0.05
    )

    output = plugin.run_inference(
        InferenceInput(modality="adherence", data_path="memory", data=signal)
    )
    assert output.success, output.error
    results = output.results
    assert set(results["event_counts"]) == {"activation", "inhalation", "exhalation"}
    assert results["doses_detected"] >= results["doses_taken"]
    assert 0 <= results["doses_taken"] <= results["doses_detected"]
    # The token names what was **heard**, not what the patient did: a
    # token like "dose_not_inhaled" claims that the drug was not
    # inhaled, and a recording cannot say that.
    assert results["adherence_status_code"] in {
        "no_actuation_detected",
        "no_inhalation_after_actuation",
        "inhalation_after_actuation",
    }
    for event in results["events"]:
        assert event["event"] in EVENT_NAMES
        assert event["duration_s"] >= MIN_EVENT_SECONDS - 1e-6
        assert 0.0 <= event["confidence"] <= 1.0


@requires_model
def test_the_session_says_what_the_recording_carried():
    """The session is a sentence, and it does not claim a dose.

    The model recognises the sounds of an inhaler session and it cannot
    tell whether the patient inhaled the drug.  So the sentence of the
    session names the sounds, and the rule that turns them into a count
    travels with it.
    """
    from plugins.base import InferenceInput

    plugin = _plugin()
    plugin.load_model()

    rng = np.random.RandomState(3)
    signal = np.zeros(SAMPLE_RATE * 8, dtype=np.float32)
    signal += rng.randn(signal.size).astype(np.float32) * 0.001
    signal[SAMPLE_RATE : SAMPLE_RATE + 64] += 0.8
    signal[2 * SAMPLE_RATE : 3 * SAMPLE_RATE] += (
        rng.randn(SAMPLE_RATE).astype(np.float32) * 0.05
    )

    output = plugin.run_inference(
        InferenceInput(modality="adherence", data_path="memory", data=signal)
    )
    assert output.success, output.error
    results = output.results

    status = results["adherence_status"]
    assert isinstance(status, str) and status.strip(), status
    assert "dose_not_inhaled" not in status
    assert "not_inhaled" not in status
    assert "drug was not inhaled" not in status
    assert "cannot tell whether" in status or "does not carry" in status, status

    rule = results["doses_taken_rule"]
    assert "actuation" in rule and "inhalation" in rule, rule
    assert "not a proof" in rule, rule

    note = results["clinical_note"]
    assert "cannot tell whether" in note, note


@requires_model
@requires_technique
def test_the_technique_estimate_is_only_reported_when_the_device_is_calibrated():
    """An uncalibrated absolute flow is not a measurement.

    The absolute level of the acoustic envelope depends on the gain of
    the recording device, and the model was fitted on the absolute level
    of one particular recording setup: a recording ten times quieter
    moves the estimate from 57 L/min to 29 L/min.  So the peak flow, the
    band and the score are absent unless the device has been calibrated.
    """
    from plugins.base import InferenceInput

    plugin = _plugin()
    plugin.load_model()

    rng = np.random.RandomState(4)
    signal = np.zeros(SAMPLE_RATE * 6, dtype=np.float32)
    signal += rng.randn(signal.size).astype(np.float32) * 0.002
    signal[SAMPLE_RATE : SAMPLE_RATE + 64] += 0.8
    signal[2 * SAMPLE_RATE : 3 * SAMPLE_RATE] += (
        rng.randn(SAMPLE_RATE).astype(np.float32) * 0.08
    )

    output = plugin.run_inference(
        InferenceInput(modality="adherence", data_path="memory", data=signal)
    )
    assert output.success, output.error
    if not output.results["techniques"]:
        pytest.skip("the synthetic session produced no inhalation segment")

    # uncalibrated: no absolute flow, no band, no score
    assert output.results["calibrated"] is False
    assert "mean_peak_flow_lpm" not in output.results
    assert output.results["technique_score"] is None
    for technique in output.results["techniques"]:
        assert technique["peak_flow_lpm"] is None
        assert technique["band"] is None
        assert technique["calibrated"] is False
        # the relative level is free of the gain and is reported
        assert technique["envelope_peak_relative"] is not None
        assert 0.0 < technique["envelope_peak_relative"] <= 1.0

    # and the warning says why
    assert any(
        "not calibrated" in warning for warning in output.results["warnings"]
    )

    # calibrated: the absolute flow is there and scales with the factor
    scaled = plugin.run_inference(
        InferenceInput(
            modality="adherence",
            data_path="memory",
            data=signal,
            options={"calibration": 2.0},
        )
    )
    assert scaled.success, scaled.error
    assert scaled.results["calibrated"] is True
    if scaled.results["techniques"]:
        # the plugin rounds the flow to 0.1 L/min
        flow = scaled.results["techniques"][0]["peak_flow_lpm"]
        assert flow is not None
        assert flow > 0.0
        assert scaled.results["techniques"][0]["calibrated"] is True
        assert scaled.results["techniques"][0]["band"] is not None
        assert "mean_peak_flow_lpm" in scaled.results

        doubled = plugin.run_inference(
            InferenceInput(
                modality="adherence",
                data_path="memory",
                data=signal,
                options={"calibration": 4.0},
            )
        )
        assert doubled.results["techniques"]
        assert doubled.results["techniques"][0]["peak_flow_lpm"] == pytest.approx(
            flow * 2.0, rel=1e-2
        )


@requires_model
def test_plugin_is_registered():
    from plugins.base import registry

    plugin = register_adherence_plugin(model_key="adherence_v1")
    assert plugin is not None
    assert registry.get("adherence") is plugin
    assert plugin.metadata.name == "adherence"
    assert plugin.lazy is True


def test_plugin_constants():
    assert HOP_SECONDS > 0.0
    assert MIN_EVENT_SECONDS > 0.0
    assert DOSE_WINDOW_SECONDS > 0.0
    assert WINDOW_SECONDS == 2.0
