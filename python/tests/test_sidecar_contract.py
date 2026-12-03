"""The contract between the app and the sidecar (W2-14).

The front end reads the answer of the sidecar: the envelope, the
``results`` of the modality and the fields inside them.  Nothing
checked that the two sides agree - a field that was renamed on one side
would have shown up as an empty panel, and a field that was renamed on
the other side would have shown up as a wrong number.

The test runs the **real** sidecar through the ASGI app and compares its
answer with a captured one that the front-end test reads
(``src/lib/fixtures/sidecar_spirometry.json``).  The two sides cannot
drift apart without this suite noticing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

FIXTURE = REPO_ROOT / "src" / "lib" / "fixtures" / "sidecar_spirometry.json"

#: The record the captured answer was made from.
SPIROMETRY_INPUT = {
    "parameters": {"FVC": 2.9, "FEV1": 1.7, "PEF": 8.5}
}

#: The keys of the envelope, as the front end declares them
#: (``src/lib/types.ts``).
ENVELOPE_KEYS = {
    "modality",
    "success",
    "results",
    "metadata",
    "error",
    "inference_time_ms",
}

#: The keys of the result of the spirometry that the front end reads.
SPIROMETRY_RESULT_KEYS = {
    "pattern",
    "pattern_probabilities",
    "gold_stage",
    "predicted_values",
    "measured_values",
    "reference_values",
    "trend",
    "change",
    "fev1_fvc_ratio",
    "clinical_note",
}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_captured_answer_has_the_envelope_of_the_app(fixture):
    # The fixture carries two keys that document it - ``_comment`` and
    # ``_input`` - and the answer itself.
    answer = {key: value for key, value in fixture.items() if not key.startswith("_")}
    assert set(answer.keys()) == ENVELOPE_KEYS | {"gpu_memory_used_mb"}
    assert fixture["modality"] == "spirometry"
    assert fixture["success"] is True
    assert fixture["error"] is None
    assert isinstance(fixture["inference_time_ms"], (int, float))


def test_the_sidecar_answers_with_the_same_keys_as_the_captured_one(client, fixture):
    response = client.post(
        "/inference",
        json={"modality": "spirometry", "input_path": "", "data": SPIROMETRY_INPUT},
    )
    assert response.status_code == 200
    answer = response.json()
    captured = {key: value for key, value in fixture.items() if not key.startswith("_")}

    assert set(answer.keys()) == set(captured.keys())
    assert set(answer["results"].keys()) == set(captured["results"].keys())
    assert set(answer["metadata"].keys()) == set(captured["metadata"].keys())


def test_the_measured_values_of_the_sidecar_are_the_measured_ones(client):
    response = client.post(
        "/inference",
        json={"modality": "spirometry", "input_path": "", "data": SPIROMETRY_INPUT},
    )
    answer = response.json()
    measured = answer["results"]["measured_values"]

    assert measured["FVC"] == pytest.approx(2.9, abs=1e-4)
    assert measured["FEV1"] == pytest.approx(1.7, abs=1e-4)
    assert measured["PEF"] == pytest.approx(8.5, abs=1e-4)
    # The ratio is computed from the measured values.
    assert measured["FEV1_FVC"] == pytest.approx(1.7 / 2.9, abs=1e-3)


def test_the_estimate_of_the_model_is_under_its_own_name(client):
    """The estimate may not be presented as a measurement.

    The front end reads ``measured_values`` and ``predicted_values`` as
    two different things, and the record store writes them with two
    different flags.  A sidecar that put the estimate into
    ``measured_values`` would turn the model's number into a
    measurement of the patient.
    """
    response = client.post(
        "/inference",
        json={"modality": "spirometry", "input_path": "", "data": SPIROMETRY_INPUT},
    )
    answer = response.json()
    measured = answer["results"]["measured_values"]
    predicted = answer["results"]["predicted_values"]

    for name, value in measured.items():
        assert value != predicted.get(name), f"{name} is the same in both"
    # The model estimated a maximum voluntary ventilation of 88 L/s;
    # a spirometer does not measure that, so it is not in the measured
    # values.
    assert "MVV" not in measured
    assert "DLCO" not in measured
    # And the app says what the estimate is.
    assert "not clinically validated" in answer["results"]["clinical_note"]


def test_a_failed_inference_still_answers_with_the_envelope(client):
    """A failure has to be readable by the app as well."""
    response = client.post(
        "/inference",
        json={"modality": "spirometry", "input_path": "", "data": {"nothing": True}},
    )
    assert response.status_code == 200
    answer = response.json()
    assert set(answer.keys()) == ENVELOPE_KEYS | {"gpu_memory_used_mb"}
    assert answer["success"] is False
    assert answer["error"]
