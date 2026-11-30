"""The live breath-sound window and the two endpoints that used to lie.

W7-40. The breath panel used to show a "latest result" that was drawn
from ``Math.random()`` — a class and a confidence that no model had
produced, on a live recording of a patient. The panel now sends every
window of the microphone to the sidecar and shows the answer of the
shipped model, and these tests hold the path there:

* the samples of one window, which arrive as a JSON list, are classified
  by the real ONNX graph (the same one the file analysis uses),
* ``/federated/info`` says what is true — there is no federated learning
  and no server, because nothing leaves the machine,
* ``/streaming/status`` names the model that actually does the work.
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

from api.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

BREATH_CLASSES = {"normal", "crackle", "wheeze", "both"}


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_one_window_of_microphone_samples_is_classified_by_the_model(client):
    """The live path: two seconds of samples, no file, the real answer."""
    rate = 16_000
    time = np.arange(rate * 2) / rate
    samples = (0.1 * np.sin(2 * np.pi * 240.0 * time)).astype(np.float32)

    response = client.post(
        "/inference",
        json={
            "modality": "breath",
            "data": samples.tolist(),
            "options": {"sample_rate": rate},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True

    results = body["results"]
    assert results["prediction"] in BREATH_CLASSES
    probabilities = results["probabilities"]
    assert set(probabilities) == BREATH_CLASSES
    assert abs(sum(probabilities.values()) - 1.0) < 1e-3


def test_the_window_is_resampled_from_the_rate_the_microphone_gave(client):
    """A 48 kHz device is resampled, not mis-read as 16 kHz."""
    rate = 48_000
    time = np.arange(rate * 2) / rate
    samples = (0.1 * np.sin(2 * np.pi * 240.0 * time)).astype(np.float32)

    response = client.post(
        "/inference",
        json={
            "modality": "breath",
            "data": samples.tolist(),
            "options": {"sample_rate": rate},
        },
    )
    assert response.status_code == 200
    assert response.json()["success"] is True


def test_federated_learning_is_reported_as_unavailable(client):
    response = client.get("/federated/info")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert "local" in body["reason"].lower()


def test_the_streaming_status_names_the_model_that_does_the_work(client):
    response = client.get("/streaming/status")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["modality"] == "breath"
    assert body["model"] == "breath_v1"
    assert body["config"]["sample_rate"] == 16_000


def test_a_window_that_carries_no_information_gets_no_finding(client):
    """Four classes, all near a quarter, is not a diagnosis.

    The plugin used to answer every window with a differential
    diagnosis — *"crackles detected, consider CHF, pneumonia or
    fibrosis"* — and it printed it at 25.8 % confidence, where chance is
    25 %. A window the model cannot separate now says so.
    """
    from plugins.breath import BreathPlugin

    plugin = BreathPlugin()
    text = plugin._interpret(
        {"normal": 0.2633, "crackle": 0.2473, "wheeze": 0.2396, "both": 0.2496}
    )
    assert "could not separate" in text
    assert "consider" not in text.lower()
    assert "CHF" not in text
    assert "pneumonia" not in text.lower()


def test_a_confident_window_states_the_class_and_the_probability():
    from plugins.breath import BreathPlugin

    plugin = BreathPlugin()
    text = plugin._interpret(
        {"normal": 0.05, "crackle": 0.85, "wheeze": 0.06, "both": 0.04}
    )
    assert "crackles" in text
    assert "85.0%" in text
    # A label is not a differential diagnosis.
    assert "CHF" not in text
    assert "fibrosis" not in text.lower()


def test_the_fabricated_inference_is_gone_from_the_front_end():
    """No component may invent a prediction.

    The check is a search of the source for the pattern the old panel
    used — a class picked at random and a probability drawn from
    ``Math.random``. It is a crude gate, and it is the only kind that
    would have caught it. Comments are left out: the file explains the
    defect it was written to fix.
    """
    component = (
        REPO_ROOT / "src" / "components" / "StreamingInference.tsx"
    ).read_text()
    code = [
        line
        for line in component.splitlines()
        if not line.strip().startswith(("*", "/*", "//"))
    ]
    code_text = "\n".join(code)
    assert "Math.random(" not in code_text
    assert "simulateInference" not in code_text
    assert "/inference" in component or "run_inference_data" in component
