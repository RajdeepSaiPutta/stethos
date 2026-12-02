"""Export the five legacy PyTorch models to ONNX.

    python -m plugins.legacy_export --all
    python -m plugins.legacy_export --model breath

These five models predate the in-house work: the breath classifier, the
X-ray classifier, the X-ray segmenter, the spirometry transformer and
the fusion head. They ran on the torch runtime, which put ~1 GB of
PyTorch into every installer and forced the CUDA leg to ship a 2.5 GB
CUDA wheel for five small networks.

Exporting them to ONNX lets the sidecar run on ONNX Runtime alone.

**Nothing about them changes.** The weights are the same, the
preprocessing is the same (the breath front end was re-implemented in
NumPy and is checked against ``torchaudio`` in
``tests/test_breath_audio.py``), and every export is verified against
the PyTorch model before it is accepted.

What does change is the **provenance**: the converted models now carry a
metadata sidecar like every other shipped model, and the sidecar says
plainly that they were trained on synthetic data and carry no clinical
validation. The hand-written cards in ``scripts/generate_model_cards.py``
are replaced by generated ones that say the same thing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.base.export import export_onnx  # noqa: E402
from plugins.legacy_specs import (  # noqa: E402
    CHEXNET_PATHOLOGIES,
    LUNG_CLASSES,
    PFT_PARAMETERS,
)

DEFAULT_MODEL_DIR = PYTHON_ROOT / "models"

#: The PyTorch checkpoints the exports are built from. They are kept out
#: of ``python/models`` on purpose: that directory is what the installer
#: ships, and the sidecar runs the ONNX graphs, not the checkpoints.
DEFAULT_CHECKPOINT_DIR = PYTHON_ROOT / "models_legacy"


# ---------------------------------------------------------------------------
# The limitations every legacy model carries. They are the same facts the
# hand-written model cards used to state.
# ---------------------------------------------------------------------------

_SYNTHETIC_LIMITATION = (
    "Trained on **synthetic** data that was generated in-house, not on "
    "measured patient data. The labels are the ones the generator drew, "
    "not the findings of a clinician."
)
_NO_VALIDATION = (
    "No clinical validation. The numbers in the training report are the "
    "performance on the synthetic validation set and say nothing about a "
    "real patient."
)
_USE_ONLY_TO_EXERCISE = (
    "Use it to exercise the workstation; do not report its findings."
)

#: The clinical-validation block every legacy model carries. They were
#: trained on synthetic data, so the honest answer is "no", and the
#: generated model card says so instead of guessing.
_NO_CLINICAL_VALIDATION = {
    "validated": False,
    "reason": (
        "Trained on synthetic data generated in-house. There is no cohort of "
        "measured patients behind this model, so it carries no clinical "
        "validation at all."
    ),
}

#: The seed of the fusion head's initialisation. The head was never
#: trained, so the exporter bakes in the initial weights; seeding them
#: makes the exported graph reproducible and lets a test rebuild the
#: very same weights.
FUSION_INIT_SEED = 20261129


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------


class _SpirometryWrapper(torch.nn.Module):
    """The spirometry transformer returns a dictionary; ONNX wants a tuple."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        output = self.model(x)
        return output["predicted"], output["pattern_logits"]


class _FusionWrapper(torch.nn.Module):
    """The fusion head takes a dictionary of modalities.

    ONNX graphs have a fixed signature, so the four modality slots become
    four inputs plus a presence flag each. The semantics are the ones of
    the original model: a missing modality is zero-padded and keeps its
    slot in the fused sequence.

    The forward pass is written out here instead of delegating to
    ``CrossAttentionFusion.forward`` because that method branches on the
    *presence* of a key in a Python dictionary. A Python branch is
    resolved while the graph is traced, so the flags would be frozen at
    their export-time values. Here the flags multiply the projected
    tokens instead, which keeps them a runtime input.

    The flag arithmetic reproduces the original exactly:

    * present - ``projection(x) + embedding``, one token;
    * absent - a single all-zero token, no embedding.

    The original only ever saw one token per modality (the plugin feeds
    class probabilities and PFT values, not sequences), so the token
    layout of the fused sequence is unchanged.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.names = list(model.modality_names)

    def forward(
        self,
        breath: torch.Tensor,
        cxr: torch.Tensor,
        spirometry: torch.Tensor,
        clinical: torch.Tensor,
        present: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tensors = [breath, cxr, spirometry, clinical]
        batch_size = breath.shape[0]

        projected = []
        for index, name in enumerate(self.names):
            x = tensors[index]
            if x.dim() == 2:
                x = x.unsqueeze(1)
            token = self.model.projections[name](x)
            token = token + self.model.modality_embeddings[index].unsqueeze(0).unsqueeze(0)
            # An absent modality contributes an all-zero token.
            token = token * present[:, index].reshape(-1, 1, 1)
            projected.append(token)

        fused = torch.cat(projected, dim=1)

        for attn, norm in zip(self.model.cross_attn_layers, self.model.layer_norms):
            attn_out, _ = attn(fused, fused, fused)
            fused = norm(fused + attn_out)

        contributions = []
        for index, name in enumerate(self.names):
            mod_tokens = fused[:, index : index + 1, :]
            contribution = self.model.contribution_head(mod_tokens).squeeze(-1)
            # The original dict simply had no entry for an absent
            # modality; here the slot is zero.
            contributions.append(contribution * present[:, index])

        fused_flat = fused.reshape(batch_size, -1)
        risk_probs = torch.softmax(self.model.risk_head(fused_flat), dim=1)
        explanation_emb = self.model.explanation_head(fused_flat)

        return (
            risk_probs,
            torch.stack(contributions, dim=1),
            explanation_emb,
        )


def _load_state(checkpoint: Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """The state dict of a legacy checkpoint, and the checkpoint itself."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        state = payload.get("model_state_dict", payload.get("model", payload))
    else:
        payload = {}
        state = payload
    state = {key: value for key, value in state.items() if hasattr(value, "shape")}
    return payload, state


# ---------------------------------------------------------------------------
# The exports
# ---------------------------------------------------------------------------


def export_breath(args) -> int:
    from plugins.breath_audio import N_MELS, SAMPLE_RATE
    from plugins.legacy_models import BreathCNN

    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINT_DIR / "breath_cnn.pt")
    payload, state = _load_state(checkpoint)

    model = BreathCNN(num_classes=4)
    model.load_state_dict(state)
    model.eval()

    # The time axis is dynamic: a recording of any length gives a
    # spectrogram of any number of frames. The channel axis is the one
    # the classifier expects - [batch, 1, mel, frames].
    dummy = torch.zeros(1, 1, N_MELS, 101, dtype=torch.float32)
    metadata = {
        "name": "breath",
        "version": "1",
        "modality": "breath_audio",
        "task": "Classifies a lung-sound recording as normal, crackle, wheeze or both",
        "input": {
            "shape": [1, 1, N_MELS, "frames"],
            "dtype": "float32",
            "sample_rate_hz": SAMPLE_RATE,
            "representation": (
                "log-mel spectrogram, 64 mel bands, 400-point FFT, 160-sample "
                "hop, decibel range [-80, 0] mapped onto [0, 1]"
            ),
        },
        "outputs": {"logits": ["normal", "crackle", "wheeze", "both"]},
        "output_names": ["logits"],
        "input_names": ["mel"],
        "vram_mb": 64,
        "classes": ["normal", "crackle", "wheeze", "both"],
        "training": {
            "dataset": "synthetic lung sounds (10 000 generated waveforms)",
            "license": "n/a — generated in-house",
            "split": "synthetic train/validation split",
            "epochs_completed": payload.get("epoch"),
            "metrics": payload.get("metrics"),
        },
        "limitations": [
            _SYNTHETIC_LIMITATION,
            _NO_VALIDATION,
            "The model cannot distinguish a real crackle from a synthetic one "
            "that looks like it.",
            _USE_ONLY_TO_EXERCISE,
        ],
        "clinical_validation": dict(_NO_CLINICAL_VALIDATION),
        "provenance": {
            "converted_from": str(checkpoint),
            "note": (
                "Exported from the PyTorch checkpoint without retraining. "
                "The NumPy front end was checked against torchaudio to 5e-5."
            ),
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["mel"],
        output_names=["logits"],
        dynamic_axes={"mel": {0: "batch", 3: "time"}, "logits": {0: "batch"}},
        metadata=metadata,
    )
    _report(result)
    return 0


def export_cxr_classifier(args) -> int:
    from plugins.legacy_models import CXRClassifier

    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINT_DIR / "cxr_classifier.pt")
    _, state = _load_state(checkpoint)

    model = CXRClassifier(num_classes=len(CHEXNET_PATHOLOGIES), pretrained=False)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.zeros(1, 3, 512, 512, dtype=torch.float32)
    metadata = {
        "name": "cxr_pathology",
        "version": "1",
        "modality": "chest_xray",
        "task": "Fourteen CheXNet-style pathology classes on a chest radiograph",
        "input": {
            "shape": [1, 3, 512, 512],
            "dtype": "float32",
            "representation": (
                "grayscale radiograph, resized to 512 x 512, replicated over "
                "three channels and normalised with the ImageNet statistics"
            ),
        },
        "outputs": {"logits": CHEXNET_PATHOLOGIES},
        "output_names": ["logits"],
        "input_names": ["image"],
        "vram_mb": 512,
        "classes": CHEXNET_PATHOLOGIES,
        "training": {
            "dataset": "synthetic radiographs (5 000 generated images)",
            "license": "n/a — generated in-house",
            "split": "synthetic train/validation split",
        },
        "limitations": [
            _SYNTHETIC_LIMITATION,
            _NO_VALIDATION,
            "The per-class AUROC of the synthetic validation set says nothing "
            "about the performance on a real chest X-ray.",
            _USE_ONLY_TO_EXERCISE,
        ],
        "clinical_validation": dict(_NO_CLINICAL_VALIDATION),
        "provenance": {
            "converted_from": str(checkpoint),
            "note": "Exported from the PyTorch checkpoint without retraining.",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        metadata=metadata,
    )
    _report(result)
    return 0


def export_cxr_segmenter(args) -> int:
    from plugins.legacy_models import MedSAMSegmenter

    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINT_DIR / "cxr_segmenter.pt")
    _, state = _load_state(checkpoint)

    model = MedSAMSegmenter(num_classes=len(LUNG_CLASSES))
    model.load_state_dict(state)
    model.eval()

    dummy = torch.zeros(1, 3, 512, 512, dtype=torch.float32)
    metadata = {
        "name": "cxr_segmentation",
        "version": "1",
        "modality": "chest_xray",
        "task": "Lung, heart and trachea segmentation of a chest radiograph",
        "input": {
            "shape": [1, 3, 512, 512],
            "dtype": "float32",
            "representation": (
                "grayscale radiograph, resized to 512 x 512, replicated over "
                "three channels and normalised with the ImageNet statistics"
            ),
        },
        "outputs": {"logits": LUNG_CLASSES},
        "output_names": ["logits"],
        "input_names": ["image"],
        "vram_mb": 256,
        "classes": LUNG_CLASSES,
        "training": {
            "dataset": "synthetic radiographs with generated masks",
            "license": "n/a — generated in-house",
            "split": "synthetic train/validation split",
        },
        "limitations": [
            _SYNTHETIC_LIMITATION,
            _NO_VALIDATION,
            "The overlay is a visualisation of the synthetic training signal, "
            "not an anatomical delineation of a real chest X-ray.",
            _USE_ONLY_TO_EXERCISE,
        ],
        "clinical_validation": dict(_NO_CLINICAL_VALIDATION),
        "provenance": {
            "converted_from": str(checkpoint),
            "note": "Exported from the PyTorch checkpoint without retraining.",
        },
    }

    result = export_onnx(
        model,
        dummy,
        args.out,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        metadata=metadata,
    )
    _report(result)
    return 0


def export_spirometry(args) -> int:
    from plugins.legacy_models import SpirometryTransformer

    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINT_DIR / "spirometry.pt")
    payload, state = _load_state(checkpoint)

    model = SpirometryTransformer()
    model.load_state_dict(state)
    model.eval()

    # The scaler travels with the checkpoint; it has to be applied to the
    # input exactly as the torch plugin did, so it goes into the sidecar.
    scaler_mean = [float(v) for v in payload.get("scaler_mean", [])]
    scaler_std = [float(v) for v in payload.get("scaler_std", [])]

    wrapper = _SpirometryWrapper(model).eval()
    dummy = torch.zeros(1, 4, len(PFT_PARAMETERS), dtype=torch.float32)
    metadata = {
        "name": "spirometry",
        "version": "1",
        "modality": "spirometry",
        "task": "Obstruction pattern and GOLD stage from a pulmonary function test",
        "input": {
            "shape": [1, "visits", len(PFT_PARAMETERS)],
            "dtype": "float32",
            "parameters": PFT_PARAMETERS,
            "representation": (
                "the PFT parameters of every visit, standardised with the "
                "training-set mean and standard deviation"
            ),
        },
        "outputs": {"predicted": PFT_PARAMETERS, "pattern_logits": ["Normal", "Obstructive", "Restrictive", "Mixed"]},
        "output_names": ["predicted", "pattern_logits"],
        "input_names": ["features"],
        "vram_mb": 64,
        "classes": ["Normal", "Obstructive", "Restrictive", "Mixed"],
        "scaler": {"mean": scaler_mean, "std": scaler_std},
        "training": {
            "dataset": "synthetic PFT traces (50 000 generated curves)",
            "license": "n/a — generated in-house",
            "split": "synthetic train/validation split",
            "epochs_completed": payload.get("epoch"),
            "metrics": payload.get("metrics"),
        },
        "limitations": [
            _SYNTHETIC_LIMITATION,
            _NO_VALIDATION,
            "The obstruction pattern - normal, obstructive, restrictive, mixed "
            "- comes from this model, and it was trained on synthetic traces: "
            "the labels are the ones the generator drew, not the findings of "
            "a clinician.",
            "The GOLD stage is derived from the **measured** FEV1 against the "
            "**GLI-2012 reference value** when the record holds the age, the "
            "sex and the height of the patient. Without those the model's own "
            "prediction is the best that is at hand, and the result says so.",
            _USE_ONLY_TO_EXERCISE,
        ],
        "clinical_validation": dict(_NO_CLINICAL_VALIDATION),
        "provenance": {
            "converted_from": str(checkpoint),
            "note": "Exported from the PyTorch checkpoint without retraining.",
        },
    }

    result = export_onnx(
        wrapper,
        dummy,
        args.out,
        input_names=["features"],
        output_names=["predicted", "pattern_logits"],
        dynamic_axes={
            "features": {0: "batch", 1: "visits"},
            "predicted": {0: "batch"},
            "pattern_logits": {0: "batch"},
        },
        metadata=metadata,
        # The transformer encoder contains a multi-head attention layer,
        # and the old TorchScript exporter froze the sequence length it
        # saw during the trace. The new exporter keeps it dynamic, which
        # is what a model that reads a whole visit history needs.
        dynamo=True,
    )
    _report(result)
    return 0


def export_fusion(args) -> int:
    from plugins.legacy_models import CrossAttentionFusion

    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINT_DIR / "fusion.pt")
    if checkpoint.exists():
        _, state = _load_state(checkpoint)
    else:
        # There is no trained fusion checkpoint: the model was never
        # trained on anything but synthetic combinations and the weights
        # were never saved. The exporter bakes in the initialisation, so
        # the ONNX model behaves exactly like the torch one did.
        print(
            f"  no checkpoint at {checkpoint} - exporting the initialisation "
            "(the fusion head was never trained)"
        )
        state = {}

    # The initialisation is seeded, so the exported graph is
    # reproducible and a test can rebuild the very same weights.
    torch.manual_seed(FUSION_INIT_SEED)
    model = CrossAttentionFusion(
        {"breath": 4, "cxr": 14, "spirometry": 11, "clinical": 20}
    )
    if state:
        model.load_state_dict(state)
    model.eval()

    wrapper = _FusionWrapper(model).eval()
    dummy = (
        torch.zeros(1, 1, 4, dtype=torch.float32),
        torch.zeros(1, 1, 14, dtype=torch.float32),
        torch.zeros(1, 1, 11, dtype=torch.float32),
        torch.zeros(1, 1, 20, dtype=torch.float32),
        torch.ones(1, 4, dtype=torch.float32),
    )
    metadata = {
        "name": "fusion",
        "version": "1",
        "modality": "multimodal",
        "task": (
            "One risk level from breath, chest X-ray, spirometry and clinical "
            "features - never produced, because the head was never trained"
        ),
        # The sidecar reports no finding for this model.  The flag is
        # machine-readable so that a caller can tell "the model said no"
        # from "the model cannot say".
        "produces_finding": False,
        "input": {
            "shape": [1, 1, "features"],
            "dtype": "float32",
            "modalities": {
                "breath": 4,
                "cxr": 14,
                "spirometry": 11,
                "clinical": 20,
            },
            "representation": (
                "one feature vector per modality plus a presence flag per "
                "modality; a missing modality is zero-padded"
            ),
        },
        "outputs": {
            "risk_probs": ["Very Low", "Low", "Moderate", "High", "Very High"],
            "contributions": ["breath", "cxr", "spirometry", "clinical"],
            "explanation_embedding": "64 numbers",
        },
        "output_names": ["risk_probs", "contributions", "explanation_embedding"],
        "input_names": ["breath", "cxr", "spirometry", "clinical", "present"],
        "vram_mb": 256,
        "classes": ["Very Low", "Low", "Moderate", "High", "Very High"],
        "training": {
            "dataset": (
                "none - the fusion head was never trained, so it has no "
                "training set at all"
            ),
            "license": "n/a - no training data was ever used",
            "split": "n/a - no training run ever happened",
        },
        "limitations": [
            "**The shipped fusion head was never trained** - it carries the "
            "initial weights of the architecture. Its risk level, its "
            "probabilities and its per-modality contributions carry no "
            "information about the patient.",
            "No clinical validation, and no training data to validate "
            "against: there is no cohort of measured patients behind this "
            "model.",
            "The sidecar therefore reports **no finding** for fusion. The "
            "graph runs so that the workstation path stays exercised, but "
            "none of its numbers are shown, exported or written into a "
            "report.",
            "It only accepts the three modalities it was built for - breath, "
            "chest X-ray and spirometry. The clinical workstations are "
            "outside of it on purpose.",
            _USE_ONLY_TO_EXERCISE,
        ],
        "clinical_validation": {
            "validated": False,
            "reason": (
                "The fusion head was never trained. There is no cohort of "
                "measured patients behind this model, so it carries no "
                "clinical validation at all."
            ),
        },
        "provenance": {
            "converted_from": str(checkpoint) if checkpoint.exists() else None,
            "init_seed": FUSION_INIT_SEED,
            "note": (
                "Exported from the PyTorch architecture without retraining. "
                "No trained fusion checkpoint has ever existed; the weights "
                "are the seeded initialisation of the architecture."
            ),
        },
    }

    result = export_onnx(
        wrapper,
        dummy,
        args.out,
        input_names=["breath", "cxr", "spirometry", "clinical", "present"],
        output_names=["risk_probs", "contributions", "explanation_embedding"],
        dynamic_axes={
            "breath": {0: "batch"},
            "cxr": {0: "batch"},
            "spirometry": {0: "batch"},
            "clinical": {0: "batch"},
            "present": {0: "batch"},
            "risk_probs": {0: "batch"},
            "contributions": {0: "batch"},
            "explanation_embedding": {0: "batch"},
        },
        metadata=metadata,
        # The cross-attention layers are multi-head attention layers; the
        # old exporter froze the batch size it saw during the trace.
        dynamo=True,
    )
    _report(result)
    return 0


EXPORTERS = {
    "breath": export_breath,
    "cxr-classifier": export_cxr_classifier,
    "cxr-segmenter": export_cxr_segmenter,
    "spirometry": export_spirometry,
    "fusion": export_fusion,
}

#: The default output file of every model.
DEFAULT_OUTPUTS = {
    "breath": "breath_v1.onnx",
    "cxr-classifier": "cxr_classifier_v1.onnx",
    "cxr-segmenter": "cxr_segmenter_v1.onnx",
    "spirometry": "spirometry_v1.onnx",
    "fusion": "fusion_v1.onnx",
}


def _report(result) -> None:
    print(
        json.dumps(
            {
                "onnx_path": str(result.onnx_path),
                "metadata_path": str(result.metadata_path) if result.metadata_path else None,
                "max_abs_diff": result.max_abs_diff,
                "verified": result.verified,
                "outputs": list(result.outputs),
                "inputs": list(result.inputs),
            },
            indent=2,
        )
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=sorted(EXPORTERS),
        help="the model to export (default: with --all, every model)",
    )
    parser.add_argument("--all", action="store_true", help="export every model")
    parser.add_argument("--out", help="the output .onnx file")
    parser.add_argument("--checkpoint", help="the .pt checkpoint to convert")
    args = parser.parse_args(argv)

    if not args.all and not args.model:
        parser.error("give --model or --all")

    selected = sorted(EXPORTERS) if args.all else [args.model]
    for name in selected:
        print(f"=== exporting {name}")
        if not args.out or len(selected) > 1:
            args.out = str(DEFAULT_MODEL_DIR / DEFAULT_OUTPUTS[name])
        elif not args.out.endswith(".onnx"):
            args.out = str(Path(args.out) / DEFAULT_OUTPUTS[name])
        EXPORTERS[name](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
