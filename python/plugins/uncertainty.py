"""Uncertainty quantification and conformal prediction.

The quantifiers are pure NumPy: the sidecar runs its models through
ONNX Runtime and does not carry the torch runtime, and the maths of
temperature scaling and split conformal prediction does not need it.

Two things are worth saying about what this module does *not* do:

* The quantifiers start **uncalibrated**. An uncalibrated quantifier
  returns the raw softmax and a single-class prediction set; it says so
  in its output (``"calibrated": false``) rather than pretending.
* Calibration needs the logits and the labels of a **validation** set.
  The caller supplies them (``POST /uq/calibrate``); the module never
  invents them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "CalibrationResult",
    "ConformalPredictor",
    "TemperatureScaler",
    "UncertaintyQuantifier",
    "create_breath_uq",
    "create_cxr_uq",
    "create_spirometry_uq",
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def _cross_entropy(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """The mean negative log-likelihood of the true labels."""
    scaled = logits / max(float(temperature), 1e-6)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def _expected_calibration_error(
    logits: np.ndarray, labels: np.ndarray, temperature: float, bins: int = 10
) -> float:
    """The difference between the confidence and the accuracy, per bin."""
    probabilities = _softmax(logits / max(float(temperature), 1e-6))
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        # The last bin is closed on the right, so a sample with a
        # confidence of exactly 1.0 is not dropped.
        if index == bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        if not mask.any():
            continue
        error += mask.mean() * abs(confidences[mask].mean() - correct[mask].mean())
    return float(error)


def _golden_section_minimum(
    function, lower: float, upper: float, iterations: int = 80
) -> float:
    """Minimise a unimodal function on ``[lower, upper]``.

    A golden-section search needs no gradient and no extra dependency;
    the temperature scaling problem is one-dimensional and smooth.
    """
    inverse_phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = float(lower), float(upper)
    c = b - inverse_phi * (b - a)
    d = a + inverse_phi * (b - a)
    fc, fd = function(c), function(d)
    for _ in range(iterations):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inverse_phi * (b - a)
            fc = function(c)
        else:
            a, c, fc = c, d, fd
            d = a + inverse_phi * (b - a)
            fd = function(d)
    return (a + b) / 2.0


@dataclass
class CalibrationResult:
    """Result of temperature scaling calibration."""

    temperature: float
    ece_before: float
    ece_after: float
    nce_before: float
    nce_after: float


class TemperatureScaler:
    """Temperature scaling for neural network calibration."""

    def __init__(self, init_temp: float = 1.5):
        self.temperature = float(init_temp)

    def calibrate(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        max_iter: int = 80,
        lr: float = 0.01,
    ) -> CalibrationResult:
        """Fit the temperature on a validation set.

        The temperature is the single parameter of the model; the
        cross-entropy of the validation set is minimised over it.
        """
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if logits.ndim != 2:
            raise ValueError("the logits must be a [n_samples, n_classes] array")
        if len(labels) != len(logits):
            raise ValueError("the labels and the logits have different lengths")

        ece_before = _expected_calibration_error(logits, labels, 1.0)
        nce_before = _cross_entropy(logits, labels, 1.0)

        def loss(log_temperature: float) -> float:
            return _cross_entropy(logits, labels, float(np.exp(log_temperature)))

        best_log_temperature = _golden_section_minimum(
            loss, np.log(0.05), np.log(20.0), iterations=max_iter
        )
        temperature = float(np.exp(best_log_temperature))

        ece_after = _expected_calibration_error(logits, labels, temperature)
        nce_after = _cross_entropy(logits, labels, temperature)

        self.temperature = temperature
        return CalibrationResult(
            temperature=temperature,
            ece_before=ece_before,
            ece_after=ece_after,
            nce_before=nce_before,
            nce_after=nce_after,
        )


class ConformalPredictor:
    """Split conformal prediction for classification."""

    def __init__(self, alpha: float = 0.1):
        """
        Args:
            alpha: Target miscoverage rate (1 - alpha = coverage)
        """
        self.alpha = alpha
        self.threshold: Optional[float] = None
        self.calibrated = False

    def calibrate(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """
        Calibrate conformal threshold on holdout set.

        Args:
            scores: [n_samples, n_classes] - softmax probabilities
            labels: [n_samples] - true labels
        Returns:
            threshold value
        """
        # Use 1 - max_prob as nonconformity score
        max_probs = scores.max(axis=1)
        nonconformity = 1 - max_probs

        # Conformal threshold
        n = len(nonconformity)
        if n == 0:
            raise ValueError("the calibration set is empty")
        q = np.ceil((n + 1) * (1 - self.alpha)) / n
        self.threshold = float(np.quantile(nonconformity, min(q, 1.0), method="higher"))
        self.calibrated = True
        return float(self.threshold)

    def predict_set(self, scores: np.ndarray) -> List[List[int]]:
        """
        Generate prediction sets for new samples.

        Args:
            scores: [n_samples, n_classes] - softmax probabilities
        Returns:
            List of prediction sets (lists of class indices)
        """
        if not self.calibrated or self.threshold is None:
            raise ValueError("Must call calibrate() first")

        prediction_sets = []
        for row in np.asarray(scores):
            # Include classes where 1 - prob <= threshold  =>  prob >= 1 - threshold
            included = np.where(row >= 1 - self.threshold)[0].tolist()
            if not included:
                # Always include at least the top prediction
                included = [int(row.argmax())]
            prediction_sets.append(included)

        return prediction_sets

    def evaluate_coverage(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> Tuple[float, float]:
        """
        Evaluate coverage and average set size on test set.

        Returns:
            (coverage, avg_set_size)
        """
        sets = self.predict_set(scores)
        covered = sum(1 for i, s in enumerate(sets) if labels[i] in s)
        coverage = covered / len(labels)
        avg_size = sum(len(s) for s in sets) / len(sets)
        return coverage, avg_size


class UncertaintyQuantifier:
    """Unified uncertainty quantification for a modality."""

    def __init__(self, n_classes: int, alpha: float = 0.1):
        self.n_classes = n_classes
        self.conformal = ConformalPredictor(alpha=alpha)
        self.temperature_scaler = TemperatureScaler()
        self.calibrated = False

    def calibrate(self, logits: Any, labels: Any) -> Dict[str, Any]:
        """Calibrate both temperature scaling and conformal prediction."""
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)

        # Temperature scaling
        cal_result = self.temperature_scaler.calibrate(logits, labels)

        # Get calibrated probabilities
        cal_probs = _softmax(logits / cal_result.temperature)

        # Conformal calibration
        self.conformal.calibrate(cal_probs, labels)
        self.calibrated = True

        return {
            "temperature": cal_result.temperature,
            "ece_before": cal_result.ece_before,
            "ece_after": cal_result.ece_after,
            "nce_before": cal_result.nce_before,
            "nce_after": cal_result.nce_after,
            "conformal_threshold": self.conformal.threshold,
            "alpha": self.conformal.alpha,
        }

    def predict_with_uncertainty(self, logits: Any) -> Dict[str, Any]:
        """
        Predict with uncertainty quantification.

        Returns:
            dict with: prediction, probabilities, prediction_set, conformal_threshold, temperature
        """
        logits = np.asarray(logits, dtype=np.float64)

        if not self.calibrated:
            logger.warning("UQ not calibrated, using raw logits")

        if self.calibrated:
            probs = _softmax(logits / self.temperature_scaler.temperature)
        else:
            probs = _softmax(logits)

        predictions = probs.argmax(axis=1)
        max_probs = probs.max(axis=1)

        # Conformal prediction sets
        if self.calibrated:
            pred_sets = self.conformal.predict_set(probs)
        else:
            pred_sets = [[int(p)] for p in predictions]

        return {
            "predictions": predictions.tolist(),
            "probabilities": probs.tolist(),
            "max_probabilities": max_probs.tolist(),
            "prediction_sets": pred_sets,
            "temperature": self.temperature_scaler.temperature if self.calibrated else 1.0,
            "conformal_threshold": self.conformal.threshold if self.calibrated else None,
            "alpha": self.conformal.alpha if self.calibrated else 0.1,
            "calibrated": self.calibrated,
        }

    def save(self, path: str) -> None:
        """Save calibration state."""
        state = {
            "temperature": self.temperature_scaler.temperature,
            "conformal_threshold": self.conformal.threshold,
            "alpha": self.conformal.alpha,
            "calibrated": self.calibrated,
        }
        with open(path, "w") as f:
            json.dump(state, f)

    def load(self, path: str) -> None:
        """Load calibration state."""
        with open(path) as f:
            state = json.load(f)
        self.temperature_scaler.temperature = float(state["temperature"])
        self.conformal.threshold = state["conformal_threshold"]
        self.conformal.alpha = state["alpha"]
        self.conformal.calibrated = state["calibrated"]
        self.calibrated = state["calibrated"]


# Convenience functions for each modality
def create_breath_uq(alpha: float = 0.1) -> UncertaintyQuantifier:
    return UncertaintyQuantifier(n_classes=4, alpha=alpha)


def create_cxr_uq(alpha: float = 0.1) -> UncertaintyQuantifier:
    return UncertaintyQuantifier(n_classes=14, alpha=alpha)


def create_spirometry_uq(alpha: float = 0.1) -> UncertaintyQuantifier:
    # pattern classification
    return UncertaintyQuantifier(n_classes=4, alpha=alpha)
