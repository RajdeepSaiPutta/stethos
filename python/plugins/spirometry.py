"""Spirometry / pulmonary function test interpretation.

A transformer reads the sequence of pulmonary function parameters and
predicts the values of the most recent visit together with an
obstruction pattern. It is served as an ONNX graph through ONNX
Runtime; the standardisation of the inputs travels in the metadata
sidecar, so the plugin and the model always agree on it.

**The model was trained on synthetic PFT traces.** It is shipped so that
the workstation can be exercised end to end; its findings are not
clinical. See ``MODEL_CARDS.md``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from plugins.base import (
    InferenceInput,
    InferenceOutput,
    ModalityMetadata,
    ModalityPlugin,
    registry,
)
from plugins.legacy_specs import OBSTRUCTION_PATTERNS, PFT_PARAMETERS

logger = logging.getLogger(__name__)

__all__ = ["SpirometryPlugin", "register_spirometry_plugin"]


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


class SpirometryPlugin(ModalityPlugin):
    """Spirometry analysis: pattern classification, GOLD staging."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "spirometry_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_std: Optional[np.ndarray] = None
        self._last_fev1: Optional[float] = None

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="spirometry",
            display_name="Spirometry Analysis",
            version="1.0.0",
            description=(
                "Pulmonary function test interpretation: obstructive/restrictive "
                "pattern, GOLD/GLI staging, longitudinal trajectory"
            ),
            input_types=["application/json", "text/csv"],
            output_types=["application/json"],
            gpu_memory_mb=64,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["pulmonology", "spirometry", "pft", "gold", "gli"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is None:
            if self.model_manager is None:
                raise RuntimeError(
                    "no model manager configured for the spirometry plugin"
                )
            self._session = self.model_manager.get(self.model_key)
            self._load_scaler()

    def _load_scaler(self) -> None:
        """The standardisation of the inputs travels with the model."""
        scaler = {}
        try:
            info = self.model_manager.registry.get(self.model_key)
            if info is not None:
                scaler = info.metadata.get("scaler", {}) or {}
        except Exception:  # pragma: no cover - defensive
            scaler = {}
        mean = scaler.get("mean") or []
        std = scaler.get("std") or []
        if len(mean) == len(PFT_PARAMETERS) and len(std) == len(PFT_PARAMETERS):
            self._scaler_mean = np.asarray(mean, dtype=np.float32)
            self._scaler_std = np.asarray(std, dtype=np.float32)

    def unload_model(self) -> None:
        self._session = None
        self._scaler_mean = None
        self._scaler_std = None

    def _parse_input(self, path: str) -> List[Dict[str, float]]:
        """Parse JSON or CSV spirometry data."""
        path = Path(path)
        if path.suffix.lower() == ".json":
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = [data]
            return data
        elif path.suffix.lower() == ".csv":
            import pandas as pd

            df = pd.read_csv(path)
            return df.to_dict("records")
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")

    def _normalize(self, data: np.ndarray) -> np.ndarray:
        if self._scaler_mean is not None and self._scaler_std is not None:
            return (data - self._scaler_mean) / (self._scaler_std + 1e-8)
        return data

    def preprocess(self, input_data: InferenceInput) -> Any:
        if input_data.data is not None:
            records = input_data.data
            if isinstance(records, dict):
                records = [records]
        else:
            records = self._parse_input(input_data.data_path)
        # Extract parameters in order
        sequences = []
        for r in records:
            seq = [r.get(p, 0.0) for p in PFT_PARAMETERS]
            sequences.append(seq)
        arr = np.array(sequences, dtype=np.float32)
        arr = self._normalize(arr)
        return arr[np.newaxis, ...]  # [1, seq_len, dim]

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        if self._session is None:
            self.load_model()
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(
            None, {input_name: np.asarray(preprocessed, dtype=np.float32)}
        )
        return {
            "predicted": np.asarray(outputs[0])[0],
            "pattern_logits": np.asarray(outputs[1])[0],
        }

    def postprocess(self, raw_output: Dict[str, Any], options: Dict[str, Any]) -> InferenceOutput:
        predicted = raw_output["predicted"]
        pattern_logits = raw_output["pattern_logits"]
        pattern_probs = _softmax(np.asarray(pattern_logits, dtype=np.float64))

        patterns = list(OBSTRUCTION_PATTERNS)
        pattern = patterns[int(np.argmax(pattern_probs))]

        # GOLD staging if obstructive
        gold_stage = None
        fev1_pred = predicted[1]  # FEV1 index
        if pattern in ["Obstructive", "Mixed"] and fev1_pred > 0:
            if fev1_pred >= 0.8:
                gold_stage = "GOLD 1 (Mild)"
            elif fev1_pred >= 0.5:
                gold_stage = "GOLD 2 (Moderate)"
            elif fev1_pred >= 0.3:
                gold_stage = "GOLD 3 (Severe)"
            else:
                gold_stage = "GOLD 4 (Very Severe)"

        # Predicted values
        predicted_dict = {
            p: float(v) for p, v in zip(PFT_PARAMETERS, predicted)
        }

        # Trend analysis (if multiple visits)
        trend = "stable"
        if getattr(self, "_last_fev1", None) is not None:
            if fev1_pred < self._last_fev1 * 0.95:
                trend = "declining"
            elif fev1_pred > self._last_fev1 * 1.05:
                trend = "improving"
        self._last_fev1 = float(fev1_pred)

        return InferenceOutput(
            modality=self.metadata.name,
            success=True,
            results={
                "pattern": pattern,
                "pattern_probabilities": {
                    p: float(v) for p, v in zip(patterns, pattern_probs)
                },
                "gold_stage": gold_stage,
                "predicted_values": predicted_dict,
                "trend": trend,
                "fev1_fvc_ratio": predicted_dict.get("FEV1_FVC", 0),
            },
            metadata={
                "model": self.model_key,
                "parameters": PFT_PARAMETERS,
            },
        )


def register_spirometry_plugin(
    model_key: str = "spirometry_v1", model_manager: Any = None
) -> None:
    plugin = SpirometryPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
