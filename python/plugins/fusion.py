"""Cross-modality fusion.

The fusion head combines the features of four modalities - breath
sounds, chest X-ray, spirometry and the clinical history - into one risk
level. It is served as an ONNX graph through ONNX Runtime.

**The shipped fusion head was never trained.** It carries the
initial weights of its architecture, so its risk level carries no
information at all; it is shipped so that the workstation can be
exercised end to end. It also only accepts the three modalities it was
built for - the clinical workstations are outside of it on purpose. See
``MODEL_CARDS.md``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from plugins.base import (
    FusionInput,
    FusionOutput,
    ModalityMetadata,
    ModalityPlugin,
    registry,
)
from plugins.legacy_specs import (
    BREATH_CLASS_NAMES,
    CHEXNET_PATHOLOGIES,
    FUSION_MODALITY_DIMS,
    PFT_PARAMETERS,
    RISK_LEVELS,
)

logger = logging.getLogger(__name__)

__all__ = ["FusionPlugin", "register_fusion_plugin"]


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


class FusionPlugin(ModalityPlugin):
    """Cross-modality fusion for comprehensive respiratory assessment."""

    #: ONNX backed plugins are loaded on first use, not at sidecar startup.
    lazy = True

    def __init__(self, model_key: str = "fusion_v1", model_manager: Any = None):
        self.model_key = model_key
        self.model_manager = model_manager
        self._session = None

        # Expected modality feature dimensions (from their respective plugins)
        self.modality_dims = dict(FUSION_MODALITY_DIMS)

    @property
    def metadata(self) -> ModalityMetadata:
        return ModalityMetadata(
            name="fusion",
            display_name="Multimodal Fusion",
            version="1.0.0",
            description=(
                "Cross-attention fusion of breath sounds, chest X-ray, "
                "spirometry, and clinical data for unified risk assessment"
            ),
            input_types=["application/json"],
            output_types=["application/json"],
            gpu_memory_mb=256,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["fusion", "multimodal", "risk-assessment", "clinical-decision-support"],
        )

    def load_model(self, device: Any = None) -> None:
        if self._session is None:
            if self.model_manager is None:
                raise RuntimeError("no model manager configured for the fusion plugin")
            self._session = self.model_manager.get(self.model_key)

    def unload_model(self) -> None:
        self._session = None

    def preprocess(self, input_data: InferenceInput) -> Any:
        """The fusion input is assembled from the other plugins' outputs."""
        return {}

    def infer(self, preprocessed: Any, options: Dict[str, Any]) -> Any:
        return {}

    def postprocess(self, raw_output: Any, options: Dict[str, Any]) -> InferenceOutput:
        raise NotImplementedError(
            "the fusion plugin is called through run_fusion()"
        )

    # -- the real entry point -----------------------------------------------

    def run_fusion(self, fusion_input: FusionInput) -> FusionOutput:
        """Run fusion inference on multiple modality outputs."""
        import time

        start = time.time()

        try:
            # Extract features from each modality output
            modality_features = {}

            for mod_name, mod_output in fusion_input.modalities.items():
                if not mod_output.success:
                    continue

                results = mod_output.results
                if mod_name == "breath":
                    # Breath: use class probabilities
                    feats = [
                        results["probabilities"].get(c, 0)
                        for c in BREATH_CLASS_NAMES
                    ]
                elif mod_name == "cxr":
                    # CXR: use pathology probabilities
                    feats = [
                        results["pathologies"].get(p, 0)
                        for p in CHEXNET_PATHOLOGIES
                    ]
                elif mod_name == "spirometry":
                    # Spirometry: use predicted values
                    feats = [
                        results["predicted_values"].get(p, 0) for p in PFT_PARAMETERS
                    ]
                elif mod_name == "clinical":
                    # Clinical: use provided features
                    feats = (
                        fusion_input.patient_context.get("features", [0] * 20)
                        if fusion_input.patient_context
                        else [0] * 20
                    )
                else:
                    continue

                modality_features[mod_name] = np.asarray(
                    feats, dtype=np.float32
                ).reshape(1, 1, -1)

            if not modality_features:
                return FusionOutput(
                    success=False,
                    error="No valid modality inputs provided",
                )

            # Run fusion
            if self._session is None:
                self.load_model()

            names = list(self.modality_dims.keys())
            feeds = []
            present = []
            for name in names:
                if name in modality_features:
                    feeds.append(modality_features[name])
                    present.append(1.0)
                else:
                    feeds.append(
                        np.zeros(
                            (1, 1, self.modality_dims[name]), dtype=np.float32
                        )
                    )
                    present.append(0.0)

            input_names = [
                i.name for i in self._session.get_inputs()
            ]
            feed = {
                input_names[index]: feeds[index] for index in range(len(names))
            }
            feed[input_names[len(names)]] = np.asarray(
                [present], dtype=np.float32
            )

            outputs = self._session.run(None, feed)
            risk_probs = np.asarray(outputs[0])[0]
            contributions = np.asarray(outputs[1])[0]

            risk_levels = list(RISK_LEVELS)
            risk_idx = int(np.argmax(risk_probs))

            contribution_map = {
                name: float(contributions[index])
                for index, name in enumerate(names)
                if present[index] > 0.5
            }

            # Generate explanation
            explanation = self._generate_explanation(
                risk_levels[risk_idx],
                contribution_map,
                fusion_input.modalities,
            )

            return FusionOutput(
                success=True,
                fused_results={
                    "risk_level": risk_levels[risk_idx],
                    "risk_probabilities": {
                        lvl: float(p) for lvl, p in zip(risk_levels, risk_probs)
                    },
                    "risk_score": float(risk_idx) / (len(risk_levels) - 1),
                },
                modality_contributions=contribution_map,
                confidence=float(np.max(risk_probs)),
                explanation=explanation,
            )

        except Exception as e:
            logger.error(f"Fusion inference failed: {e}")
            return FusionOutput(success=False, error=str(e))

    def _generate_explanation(
        self,
        risk_level: str,
        contributions: Dict[str, float],
        modalities: Dict[str, Any],
    ) -> str:
        """Generate clinical explanation."""
        # Sort modalities by contribution
        sorted_mods = sorted(
            contributions.items(), key=lambda x: x[1], reverse=True
        )
        top_mod = sorted_mods[0][0] if sorted_mods else "unknown"

        mod_descriptions = {
            "breath": "auscultation findings",
            "cxr": "chest X-ray findings",
            "spirometry": "pulmonary function tests",
            "clinical": "clinical history",
        }

        explanation = f"Overall risk: {risk_level}. "

        if risk_level in ["High", "Very High"]:
            explanation += "Urgent clinical evaluation recommended. "
        elif risk_level == "Moderate":
            explanation += "Close monitoring and therapy optimization advised. "
        else:
            explanation += "Continue current management with routine follow-up. "

        explanation += f"Primary driver: {mod_descriptions.get(top_mod, top_mod)} "

        # Add specific findings
        findings = []
        for mod_name, mod_output in modalities.items():
            if not mod_output.success:
                continue
            results = mod_output.results
            if mod_name == "breath" and results.get("prediction") != "normal":
                findings.append(f"breath: {results['prediction']}")
            elif mod_name == "cxr" and results.get("positive_findings"):
                findings.append(
                    f"CXR: {', '.join(results['positive_findings'][:3])}"
                )
            elif mod_name == "spirometry" and results.get("pattern") != "Normal":
                findings.append(f"spirometry: {results['pattern']} pattern")

        if findings:
            explanation += f"Key findings: {'; '.join(findings)}."

        return explanation


def register_fusion_plugin(
    model_key: str = "fusion_v1", model_manager: Any = None
) -> None:
    plugin = FusionPlugin(model_key=model_key, model_manager=model_manager)
    registry.register(plugin)
