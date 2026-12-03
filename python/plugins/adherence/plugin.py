"""Sidecar inference plugin for the inhaler adherence models.

The plugin analyses a recording of an inhaler session and answers the two
questions a clinician asks about inhaler technique:

* **Was the dose taken?** - the event model sweeps the recording and finds
  the actuations, inhalations and exhalations; a session with an actuation
  followed by an inhalation is a taken dose.
* **Was the dose inhaled properly?** - for every inhalation the technique
  model estimates the peak inspiratory flow from the acoustic envelope.
  A dry-powder inhaler needs about 35 L/min or more; below that the dose
  is largely deposited in the throat and the therapy fails.

The absolute flow estimate depends on the microphone gain of the device,
so the plugin accepts a **calibration**: one reference inhalation with a
known peak flow on the patient's own device scales every later estimate.

Inference runs through ONNX Runtime (CUDA execution provider when
available, CPU otherwise); the models are loaded lazily by the shared
``ModelManager``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from plugins.adherence.audio import (
    N_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    WINDOW_SECONDS,
    amplitude_envelope,
    envelope_features,
    load_audio,
    log_mel,
    resample,
)
from plugins.adherence.specs import EVENT_INDEX, EVENT_NAMES, TECHNIQUE_BANDS
from plugins.base import InferenceInput, InferenceOutput, ModalityMetadata, ModalityPlugin

logger = logging.getLogger(__name__)

__all__ = ["AdherencePlugin", "register_adherence_plugin"]

#: Hop between two analysis windows, in seconds.
HOP_SECONDS = 0.25
#: Minimum duration of an accepted event, in seconds.
MIN_EVENT_SECONDS = 0.4
#: An actuation has to be followed by an inhalation within this many
#: seconds for the dose to count as taken.
DOSE_WINDOW_SECONDS = 5.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def _merge_segments(
    labels: List[str], times: List[float], hop: float
) -> List[Dict[str, Any]]:
    """Merge consecutive windows with the same label into one segment."""
    segments: List[Dict[str, Any]] = []
    for label, time in zip(labels, times):
        if segments and segments[-1]["label"] == label:
            segments[-1]["end_s"] = time + hop
            segments[-1]["confidence"] = max(
                segments[-1]["confidence"], segments[-1]["last_confidence"]
            )
            segments[-1]["last_confidence"] = 0.0
            continue
        segments.append(
            {
                "label": label,
                "start_s": time,
                "end_s": time + hop,
                "confidence": 0.0,
                "last_confidence": 0.0,
            }
        )
    return segments


class AdherencePlugin(ModalityPlugin):
    """Inhaler session adherence and technique."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(
        self,
        model_key: str = "adherence_v1",
        technique_model_key: str = "adherence_technique_v1",
        model_manager: Any = None,
    ):
        self.model_key = model_key
        self.technique_model_key = technique_model_key
        self.model_manager = model_manager
        self._session = None
        self._technique_session = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="adherence",
            display_name="Inhaler Adherence & Technique",
            version="1.0",
            description=(
                "Analyses a recording of an inhaler session: hears the "
                "actuation, inhalation and exhalation events and reports the "
                "relative strength of every inhalation. It hears the sounds of "
                "the session, so it cannot tell whether the drug was inhaled; "
                "the count is of sounds, never of doses. The absolute peak "
                "flow is reported only for a calibrated recording."
            ),
            input_types=["audio/wav", "application/x-npy"],
            output_types=["application/json"],
            gpu_memory_mb=128,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["adherence", "inhaler", "technique", "audio"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is None:
            if self.model_manager is None:
                raise RuntimeError("no model manager configured for the adherence plugin")
            self._session = self.model_manager.get(self.model_key)
        if self._technique_session is None:
            try:
                self._technique_session = self.model_manager.get(self.technique_model_key)
            except Exception:
                logger.warning(
                    "technique model %s unavailable - the report will omit the flow estimate",
                    self.technique_model_key,
                )
                self._technique_session = None

    def unload_model(self) -> None:
        self._session = None
        self._technique_session = None

    # -- preprocessing ------------------------------------------------------

    def preprocess(self, input_data: InferenceInput) -> Any:
        source = input_data.data if input_data.data is not None else input_data.data_path
        if isinstance(source, np.ndarray):
            samples = source.astype(np.float32).ravel()
            rate = int(input_data.options.get("sample_rate", SAMPLE_RATE))
        else:
            path = str(source)
            suffix = Path(path).suffix.lower()
            if suffix == ".npy":
                samples = np.load(path).astype(np.float32).ravel()
                rate = int(input_data.options.get("sample_rate", SAMPLE_RATE))
            elif suffix == ".wav":
                samples, rate = load_audio(path)
            else:
                raise ValueError(f"unsupported adherence input format: {suffix}")
        signal = resample(samples, rate, SAMPLE_RATE)
        return {"signal": signal, "sample_rate": SAMPLE_RATE}

    # -- inference ----------------------------------------------------------

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        signal = preprocessed["signal"]
        window = int(SAMPLE_RATE * WINDOW_SECONDS)
        hop = int(SAMPLE_RATE * HOP_SECONDS)
        if signal.size < window // 2:
            return {"windows": [], "times": [], "signal": signal}

        input_name = self._session.get_inputs()[0].name
        windows: List[np.ndarray] = []
        times: List[float] = []
        for start in range(0, max(1, signal.size - window // 2), hop):
            chunk = signal[start : start + window]
            if chunk.size < window:
                chunk = np.pad(chunk, (0, window - chunk.size))
            mel = log_mel(chunk)
            windows.append(mel[None, None, :, :])
            times.append(start / float(SAMPLE_RATE))
            if start + window >= signal.size:
                break

        batch = np.concatenate(windows, axis=0).astype(np.float32)
        outputs = self._session.run(None, {input_name: batch})[0]
        return {"logits": np.asarray(outputs), "times": times, "signal": signal}

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        logits = raw_output.get("logits")
        signal = raw_output["signal"]
        if logits is None or len(raw_output.get("times", [])) == 0:
            return InferenceOutput(
                modality=self.metadata.name,
                success=False,
                error="the recording is too short to analyse",
                metadata={"model": self.model_key},
            )

        probabilities = np.stack([_softmax(row) for row in logits])
        predictions = probabilities.argmax(axis=1)
        labels = [EVENT_NAMES[int(p)] for p in predictions]
        times = raw_output["times"]

        segments = _merge_segments(labels, times, HOP_SECONDS)
        # The merge helper keeps the running confidence in ``last_confidence``;
        # fold it back into the segment confidence.
        for index, label in enumerate(labels):
            for segment in segments:
                if segment["start_s"] <= times[index] < segment["end_s"]:
                    segment["confidence"] = max(
                        segment["confidence"], float(probabilities[index].max())
                    )
                    break

        events = []
        for segment in segments:
            duration = segment["end_s"] - segment["start_s"]
            if duration < MIN_EVENT_SECONDS or segment["label"] == "background":
                continue
            events.append(
                {
                    "event": segment["label"],
                    "start_s": round(segment["start_s"], 2),
                    "end_s": round(segment["end_s"], 2),
                    "duration_s": round(duration, 2),
                    "confidence": round(segment["confidence"], 3),
                }
            )

        actuations = [e for e in events if e["event"] == "activation"]
        inhalations = [e for e in events if e["event"] == "inhalation"]
        exhalations = [e for e in events if e["event"] == "exhalation"]

        # A dose counts as taken when an actuation is followed by an
        # inhalation within the dose window.
        doses_taken = 0
        for actuation in actuations:
            if any(
                0 <= inhalation["start_s"] - actuation["start_s"] <= DOSE_WINDOW_SECONDS
                for inhalation in inhalations
            ):
                doses_taken += 1

        calibration = float(options.get("calibration", 1.0) or 1.0)
        techniques = []
        for inhalation in inhalations:
            estimate = self._estimate_flow(signal, inhalation, calibration)
            if estimate is not None:
                techniques.append(estimate)

        # The gain of the recording device cancels out in the ratio to
        # the strongest inhalation of the same session, so that profile is
        # reported whether the recording is calibrated or not.
        strongest = max((t["envelope_peak"] for t in techniques), default=0.0)
        for estimate in techniques:
            estimate["envelope_peak_relative"] = (
                round(estimate["envelope_peak"] / strongest, 3)
                if strongest > 0
                else None
            )
            estimate.pop("envelope_peak", None)

        calibrated = bool(calibration != 1.0)
        results: Dict[str, Any] = {
            "events": events,
            "event_counts": {
                "activation": len(actuations),
                "inhalation": len(inhalations),
                "exhalation": len(exhalations),
            },
            "doses_detected": len(actuations),
            "doses_taken": doses_taken,
            "techniques": techniques,
            "technique_score": _technique_score(techniques),
            # The session in a sentence and the rule that produced it.
            # The machine token is kept beside it for the code that wants
            # to switch on it; every surface that *prints* the session
            # prints the sentence, because a token like
            # "dose_not_inhaled" claims something about the patient that
            # the recording does not carry.
            "adherence_status": _adherence_status_text(
                len(actuations), doses_taken, DOSE_WINDOW_SECONDS
            ),
            "adherence_status_code": _adherence_status(len(actuations), doses_taken),
            "doses_taken_rule": (
                f"A dose counts as taken when the model detected an "
                f"actuation followed by an inhalation within "
                f"{DOSE_WINDOW_SECONDS:g} s. The count is what the "
                f"recording carries, not a proof that the drug was inhaled."
            ),
            "warnings": _warnings(actuations, inhalations, techniques),
        }
        if calibrated and techniques:
            results["mean_peak_flow_lpm"] = round(
                float(np.mean([t["peak_flow_lpm"] for t in techniques])), 1
            )
        results["calibrated"] = calibrated
        results["clinical_note"] = (
            "Automated analysis of an inhaler session recording. The model "
            "recognises the sounds of the session - the actuation, the "
            "inhalation and the exhalation - and it cannot tell whether "
            "the patient inhaled the drug. The peak inspiratory flow "
            "estimate depends on the microphone gain and should be "
            "calibrated on the patient's own device. Confirm the technique "
            "in clinic."
        )
        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results=results,
            metadata={
                "model": self.model_key,
                "technique_model": self.technique_model_key if self._technique_session else None,
                "sample_rate_hz": SAMPLE_RATE,
                "calibration": calibration,
            },
        )

    # -- technique ----------------------------------------------------------

    def _estimate_flow(
        self, signal: np.ndarray, inhalation: Dict[str, Any], calibration: float
    ) -> Optional[Dict[str, Any]]:
        """Estimate the peak inspiratory flow of one inhalation.

        The **absolute** estimate needs the gain of the recording device.
        The reference corpus was recorded with one microphone at one
        distance, and the model was fitted on the absolute level of that
        envelope: a recording ten times quieter moves the estimate from
        57 L/min to 29 L/min and changes the technique band of four
        inhalations out of five.  So the absolute flow and the band are
        only reported when the recording has been calibrated, and they are
        **absent** - not zero - when it has not.

        The relative level - how strong this inhalation was against the
        strongest inhalation of the same session - is free of the gain and
        is always reported.
        """
        if self._technique_session is None:
            return None
        start = int(inhalation["start_s"] * SAMPLE_RATE)
        end = int(inhalation["end_s"] * SAMPLE_RATE)
        # Widen the window a little: the peak of the envelope sits inside
        # the inhalation, but the edges are cut by the classifier windows.
        pad = int(0.15 * SAMPLE_RATE)
        chunk = signal[max(0, start - pad) : min(signal.size, end + pad)]
        if chunk.size < SAMPLE_RATE // 4:
            return None
        envelope = amplitude_envelope(chunk, SAMPLE_RATE)
        features = envelope_features(envelope)
        input_name = self._technique_session.get_inputs()[0].name
        log_flow = float(
            self._technique_session.run(None, {input_name: features[None, :].astype(np.float32)})[0]
            .reshape(-1)[0]
        )
        calibrated = bool(calibration != 1.0)
        estimate: Dict[str, Any] = {
            "start_s": inhalation["start_s"],
            "duration_s": inhalation["duration_s"],
            "calibrated": calibrated,
            # the absolute level of the envelope, kept so that the session
            # can be compared against itself
            "envelope_peak": float(np.exp(features[0])),
        }
        if calibrated:
            flow = float(np.exp(log_flow)) * float(calibration)
            band = "inadequate"
            for name, low, high in TECHNIQUE_BANDS:
                if low <= flow < high:
                    band = name
                    break
            estimate["peak_flow_lpm"] = round(flow, 1)
            estimate["band"] = band
        else:
            # An absolute flow that depends on an unknown microphone gain
            # is not a measurement. It is absent, not zero.
            estimate["peak_flow_lpm"] = None
            estimate["band"] = None
        return estimate


def _technique_score(techniques: List[Dict[str, Any]]) -> Optional[float]:
    """A 0-100 score from the estimated peak flow of the session.

    The score is built on the **absolute** peak flow, so it needs a
    calibrated recording: an uncalibrated estimate is not a measurement
    and the score is absent rather than wrong.
    """
    flows = [
        t["peak_flow_lpm"]
        for t in techniques
        if t.get("peak_flow_lpm") is not None
    ]
    if not flows:
        return None
    # 35 L/min is the threshold a dry-powder inhaler needs; 60 L/min is
    # comfortably above it.
    median = float(np.median(flows))
    score = 100.0 * (median / 60.0)
    return int(round(max(0.0, min(100.0, score))))


def _adherence_status(actuations: int, doses_taken: int) -> str:
    """The machine token of the session, and nothing more.

    The token names **what was heard**, not what the patient did.  The
    model recognises the sounds of an inhaler session; it cannot tell
    whether the drug was inhaled, so a token that says "dose taken"
    would claim something the recording does not carry.
    """
    if actuations == 0:
        return "no_actuation_detected"
    if doses_taken == 0:
        return "no_inhalation_after_actuation"
    return "inhalation_after_actuation"


def _adherence_status_text(
    actuations: int, doses_taken: int, window_seconds: float
) -> str:
    """The session in one sentence, with the rule that produced it.

    Every surface that shows the session shows this sentence: the panel,
    the PDF, the DICOM SR and the FHIR bundle.  A machine token printed
    in a report ("dose_not_inhaled") is a claim about the patient that
    the recording cannot support.
    """
    caveat = (
        "The model hears the sounds of the session; it cannot tell whether "
        "the drug was inhaled."
    )
    if actuations == 0:
        return (
            "No actuation was heard in the recording. The patient may have "
            "taken the dose without the recording carrying the sound of it. "
            + caveat
        )
    if doses_taken == 0:
        return (
            f"An actuation was heard and no inhalation was heard after it "
            f"within {window_seconds:g} s. The recording does not carry the "
            f"sound of an inhalation; it does not carry the fact that the "
            f"drug was not inhaled either. " + caveat
        )
    return (
        f"An inhalation was heard after {doses_taken} of the {actuations} "
        f"actuations, within {window_seconds:g} s of the actuation. "
        + caveat
    )


def _warnings(
    actuations: List[Dict[str, Any]],
    inhalations: List[Dict[str, Any]],
    techniques: List[Dict[str, Any]],
) -> List[str]:
    warnings: List[str] = []
    if not actuations:
        warnings.append(
            "No inhaler actuation was detected in this recording - the dose "
            "was either missed or the recording does not contain the inhaler."
        )
    if actuations and not inhalations:
        warnings.append(
            "The inhaler was actuated but no inhalation was detected - the "
            "dose may not have been inhaled."
        )
    uncalibrated = [t for t in techniques if not t.get("calibrated")]
    if uncalibrated:
        warnings.append(
            "The recording is not calibrated: the peak flow estimate and the "
            "technique band depend on the microphone gain of the device and "
            "are therefore not reported. Calibrate the device with one "
            "reference inhalation of a known peak flow to get them."
        )
    inadequate = [t for t in techniques if t.get("band") == "inadequate"]
    if inadequate:
        warnings.append(
            f"{len(inadequate)} inhalation(s) were too fast for a dry-powder "
            "inhaler (below 35 L/min); check the patient's technique."
        )
    return warnings


def register_adherence_plugin(
    model_key: str = "adherence_v1",
    technique_model_key: str = "adherence_technique_v1",
    model_manager: Any = None,
) -> Optional[AdherencePlugin]:
    """Register the adherence plugin with the global registry."""
    from plugins.base import registry

    plugin = AdherencePlugin(
        model_key=model_key,
        technique_model_key=technique_model_key,
        model_manager=model_manager,
    )
    registry.register(plugin)
    logger.info("registered plugin: %s", plugin.metadata.name)
    return plugin
