"""Cross-modality fusion.

The fusion head combines the features of three modalities - breath
sounds, chest X-ray and spirometry - into one risk level. It is served
as an ONNX graph through ONNX Runtime.

**The shipped fusion head was never trained.** It carries the
initial weights of its architecture, so its risk level carries no
information at all; it is shipped so that the workstation can be
exercised end to end. It takes the three modalities it was built for -
the clinical workstation is outside of it on purpose, and the rule that
decides which modalities are allowed is in ``src/lib/fusion.ts``. See
``MODEL_CARDS.md``.

Because of that, :meth:`FusionPlugin.run_fusion` does **not** report the
numbers the graph produces.  A risk level, five probabilities and four
contributions read like a finding, and an untrained network's answer is
not one.  The request is served, the graph is run so that the
workstation path stays exercised, and the answer says plainly that there
is no finding - without a single number.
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
)

logger = logging.getLogger(__name__)

__all__ = ["FusionPlugin", "register_fusion_plugin"]

#: Why the fusion head cannot answer.  It is the same sentence the model
#: card and the README carry, so the panel, the report and the card all
#: say the same thing.
FUSION_UNAVAILABLE_REASON = (
    "The fusion head shipped with Stethos was never trained: it carries the "
    "initial weights of its architecture, so its risk level, its "
    "probabilities and its per-modality contributions carry no information "
    "about the patient. The sidecar runs the graph so that the workstation "
    "path stays exercised, but it reports no finding. Use the individual "
    "modalities for the assessment."
)

#: The explanation the panel and the report show instead of a risk level.
FUSION_UNAVAILABLE_EXPLANATION = (
    "No fusion finding: the multimodal head was never trained, so it cannot "
    "assess risk. The individual modalities stand on their own - read them "
    "rather than this panel."
)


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
                "Cross-attention fusion of breath sounds, chest X-ray and "
                "spirometry. The head was never trained, so it reports no "
                "finding and no risk level."
            ),
            input_types=["application/json"],
            output_types=["application/json"],
            gpu_memory_mb=256,
            supported_devices=["cuda", "rocm", "cpu"],
            tags=["fusion", "multimodal", "untrained"],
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
        """Run the fusion graph and report what it can honestly report.

        The graph is an **untrained** network, so its outputs are not
        reported.  The request is served and the answer says that there is
        no finding - it never carries a risk level, a probability or a
        contribution, because a number that came out of an untrained
        network would be read as a finding and is not one.
        """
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

            # The graph runs so that the workstation path stays exercised.
            # Its outputs are the response of an untrained network to these
            # features; they are not read out, and nothing below reports
            # them.
            self._session.run(None, feed)

            logger.debug(
                "the fusion graph ran on %d modalities; the head was never "
                "trained, so no finding is reported",
                len(modality_features),
            )

            return FusionOutput(
                success=True,
                available=False,
                reason=FUSION_UNAVAILABLE_REASON,
                fused_results={},
                modality_contributions={},
                # No confidence: the head was never trained, so it has no
                # confidence to report.  A confidence of zero would be a
                # statement about the model.
                confidence=None,
                explanation=FUSION_UNAVAILABLE_EXPLANATION,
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
        """Build the sentence a *trained* fusion head would explain itself with.

        The shipped head was never trained, so
        :meth:`run_fusion` never calls this: there is no risk level to
        explain and no contribution to point at.  The method is kept
        because it is the contract a future, trained head has to meet -
        and because "urgent clinical evaluation recommended" must never
        be generated from an untrained network.
        """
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
