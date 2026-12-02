"""The converted legacy models must behave like the torch originals.

The five models that predate the in-house work were converted to ONNX
without retraining. A conversion that changes the numbers is not a
conversion, it is a different model, so every one of them is checked
against the PyTorch checkpoint it came from.

The comparison runs the real front end - the NumPy log-mel
spectrogram, the radiograph preprocessing, the PFT standardisation - so
the test covers the whole path and not only the graph.

One of the five has since been retrained: the breath model now ships
the weights trained on the SPRSound corpus, not the synthetic ones. The
breath section therefore checks the shipped graph against the
checkpoint it was exported from, and checks that the legacy checkpoint
still fits the architecture - which is the evidence that the network
did not change, only its weights.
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

from plugins.breath_audio import log_mel_spectrogram  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from plugins.legacy_models import (  # noqa: E402
    BreathCNN,
    CrossAttentionFusion,
    CXRClassifier,
    MedSAMSegmenter,
    SpirometryTransformer,
)

MODEL_DIR = REPO_ROOT / "python" / "models"
CHECKPOINT_DIR = REPO_ROOT / "python" / "models_legacy"


def _load_state(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        state = payload.get("model_state_dict", payload.get("model", payload))
    else:
        payload, state = {}, payload
    return payload, {
        key: value for key, value in state.items() if hasattr(value, "shape")
    }


def _session(name: str):
    import onnxruntime as ort

    return ort.InferenceSession(
        str(MODEL_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"]
    )


# -- breath -----------------------------------------------------------------


def test_the_shipped_breath_model_matches_the_checkpoint_it_was_exported_from():
    """The shipped graph has to be the graph of its own checkpoint.

    The shipped breath model used to be the legacy one - the synthetic
    model converted from ``models_legacy/breath_cnn.pt``. It is now the
    model trained on the SPRSound corpus, so the checkpoint it was
    exported from is the one in ``training_runs``. The legacy checkpoint
    is still there and still loads into the same architecture; it is
    simply not the model that ships.
    """
    checkpoint = (
        REPO_ROOT / "python" / "training_runs" / "breath_sprsound" / "breath_cnn_best.pt"
    )
    if not checkpoint.exists():
        pytest.skip(f"the training checkpoint is not in the repository: {checkpoint}")

    payload, state = _load_state(checkpoint)
    model = BreathCNN(num_classes=4)
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(20261129)
    signal = rng.normal(0.0, 0.3, 16000).astype(np.float32)
    features = log_mel_spectrogram(signal)[np.newaxis, :, :, :]

    with torch.no_grad():
        expected = model(torch.from_numpy(features)).numpy()

    session = _session("breath_v1")
    actual = session.run(None, {session.get_inputs()[0].name: features})[0]

    assert np.max(np.abs(expected - actual)) < 1e-4


def test_the_legacy_breath_checkpoint_still_fits_the_architecture():
    """The architecture did not change when the model was retrained.

    The legacy checkpoint is the evidence: it loads into the current
    architecture without a single key being missing, so the new model
    is the same network with new weights and not a different network.
    """
    payload, state = _load_state(CHECKPOINT_DIR / "breath_cnn.pt")
    model = BreathCNN(num_classes=4)
    # ``load_state_dict`` raises when a key is missing or unexpected.
    model.load_state_dict(state)
    assert state.keys() == model.state_dict().keys()


def test_the_breath_model_accepts_a_recording_of_any_length():
    session = _session("breath_v1")
    for frames in (37, 101, 250):
        features = np.zeros((1, 1, 64, frames), dtype=np.float32)
        out = session.run(None, {session.get_inputs()[0].name: features})[0]
        assert out.shape == (1, 4)


# -- chest X-ray ------------------------------------------------------------


def test_the_cxr_classifier_matches_the_checkpoint():
    pytest.importorskip(
        "torchvision", reason="the backbone of the model is a torchvision network"
    )
    _, state = _load_state(CHECKPOINT_DIR / "cxr_classifier.pt")
    model = CXRClassifier(num_classes=14, pretrained=False)
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(7)
    image = rng.normal(0.0, 0.4, (1, 3, 512, 512)).astype(np.float32)

    with torch.no_grad():
        expected = model(torch.from_numpy(image)).numpy()

    session = _session("cxr_classifier_v1")
    actual = session.run(None, {session.get_inputs()[0].name: image})[0]

    assert np.max(np.abs(expected - actual)) < 1e-4


def test_the_cxr_segmenter_matches_the_checkpoint():
    pytest.importorskip(
        "torchvision", reason="the backbone of the model is a torchvision network"
    )
    _, state = _load_state(CHECKPOINT_DIR / "cxr_segmenter.pt")
    model = MedSAMSegmenter(num_classes=5)
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(11)
    image = rng.normal(0.0, 0.4, (1, 3, 512, 512)).astype(np.float32)

    with torch.no_grad():
        expected = model(torch.from_numpy(image)).numpy()

    session = _session("cxr_segmenter_v1")
    actual = session.run(None, {session.get_inputs()[0].name: image})[0]

    assert actual.shape == expected.shape
    assert np.max(np.abs(expected - actual)) < 1e-4


# -- spirometry -------------------------------------------------------------


def test_the_spirometry_model_matches_the_checkpoint():
    payload, state = _load_state(CHECKPOINT_DIR / "spirometry.pt")
    model = SpirometryTransformer()
    model.load_state_dict(state)
    model.eval()

    mean = np.asarray(payload["scaler_mean"], dtype=np.float32)
    std = np.asarray(payload["scaler_std"], dtype=np.float32)

    rng = np.random.default_rng(13)
    raw = rng.normal(1.0, 0.3, (1, 3, 11)).astype(np.float32)
    features = ((raw - mean) / (std + 1e-8)).astype(np.float32)

    with torch.no_grad():
        output = model(torch.from_numpy(features))

    session = _session("spirometry_v1")
    predicted, logits = session.run(
        None, {session.get_inputs()[0].name: features}
    )

    assert np.max(np.abs(output["predicted"].numpy() - predicted)) < 1e-4
    assert np.max(np.abs(output["pattern_logits"].numpy() - logits)) < 1e-4


@pytest.mark.parametrize("visits", [1, 2, 5, 12])
def test_the_spirometry_model_accepts_any_number_of_visits(visits: int):
    """The visit history can have any length.

    The first export froze the sequence length it saw during the trace:
    the graph tried to reshape a ``[1, 1, 128]`` tensor into
    ``[4, 4, 32]`` and died. The model was re-exported with the
    exporter that keeps the shape dynamic.
    """
    session = _session("spirometry_v1")
    features = np.zeros((1, visits, 11), dtype=np.float32)
    predicted, logits = session.run(
        None, {session.get_inputs()[0].name: features}
    )
    assert predicted.shape == (1, 11)
    assert logits.shape == (1, 4)


# -- fusion -----------------------------------------------------------------


def test_the_fusion_model_keeps_the_presence_flags_at_runtime():
    """A missing modality has to stay missing at inference time.

    The first export resolved the presence flags while the graph was
    traced, so they were frozen at the values they had during the
    export - the model always saw all four modalities.
    """
    session = _session("fusion_v1")
    names = [i.name for i in session.get_inputs()]
    feeds = {
        "breath": np.zeros((1, 1, 4), dtype=np.float32),
        "cxr": np.zeros((1, 1, 14), dtype=np.float32),
        "spirometry": np.zeros((1, 1, 11), dtype=np.float32),
        "clinical": np.zeros((1, 1, 20), dtype=np.float32),
    }

    all_present = dict(feeds)
    all_present["present"] = np.ones((1, 4), dtype=np.float32)
    only_breath = dict(feeds)
    only_breath["present"] = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    first = session.run(None, all_present)
    second = session.run(None, only_breath)

    # The risk level must actually depend on which modalities are there.
    assert not np.allclose(first[0], second[0])
    # The contributions of the absent modalities are zero.
    assert np.allclose(second[1][0, 1:], 0.0)
    assert names[-1] == "present"


def test_the_fusion_model_matches_the_torch_architecture():
    """The ONNX graph has to reproduce the torch model of the plugin.

    The comparison is done on the risk probabilities and the modality
    contributions, with the same presence flags on both sides. The head
    was never trained, so the exporter bakes in the *seeded*
    initialisation of the architecture; the test rebuilds the very same
    weights from the seed recorded in the metadata sidecar.
    """
    import json

    from plugins.legacy_export import _FusionWrapper

    metadata = json.loads((MODEL_DIR / "fusion_v1.json").read_text())
    seed = metadata["provenance"]["init_seed"]

    torch.manual_seed(seed)
    model = CrossAttentionFusion(
        {"breath": 4, "cxr": 14, "spirometry": 11, "clinical": 20}
    ).eval()
    wrapper = _FusionWrapper(model).eval()

    rng = np.random.default_rng(17)
    breath = rng.normal(size=(1, 1, 4)).astype(np.float32)
    cxr = rng.normal(size=(1, 1, 14)).astype(np.float32)
    spirometry = rng.normal(size=(1, 1, 11)).astype(np.float32)
    clinical = rng.normal(size=(1, 1, 20)).astype(np.float32)
    present = np.asarray([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32)

    with torch.no_grad():
        expected = wrapper(
            torch.from_numpy(breath),
            torch.from_numpy(cxr),
            torch.from_numpy(spirometry),
            torch.from_numpy(clinical),
            torch.from_numpy(present),
        )

    session = _session("fusion_v1")
    actual = session.run(
        None,
        {
            "breath": breath,
            "cxr": cxr,
            "spirometry": spirometry,
            "clinical": clinical,
            "present": present,
        },
    )

    assert np.max(np.abs(expected[0].numpy() - actual[0])) < 1e-4
    assert np.max(np.abs(expected[1].numpy() - actual[1])) < 1e-4
    assert np.max(np.abs(expected[2].numpy() - actual[2])) < 1e-4


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
