"""The train/serve parity of the survival model, **without the corpus**.

The survival model was the worst of the nine models that were audited
between their training front end and their runtime front end (W11): the
sidecar compressed the rows of the feature table instead of its columns
and served the graph raw features, because the checkpoint carried the
statistics of the *already standardised* table - 0 and 1 - instead of
the scaling parameters of the cohort. The concordance index of the
shipped path was 0.55 where the model was worth 0.64.

The tests that caught it needed the **corpus** - the 422-patient feature
table - and the corpus is not in the repository: it is 12 GB of DICOM
that is downloaded and prepared on the machine that trains the model.
So the tests that protected the fix could not run on the machine that
ships it, and could not run in the gate at all.

This file holds the tests that need **no corpus**:

* the shipped graph must be **the checkpoint that was trained** - the
  ONNX graph and the training checkpoint must answer the same way for
  the same patient;
* the runtime road (the sidecar: compress, select, standardise) and the
  training road (the trainer: the same three steps) must produce the
  same matrix;
* the metadata that travels with the model must be the metadata of that
  same run - the scaling parameters, the feature indices and the cohort
  the patient is placed against.

The checkpoint is 50 KB and lives in the repository, so these tests can
never be skipped. The tests that need the cohort itself - the
concordance index on the real patients - stay where they are, marked
``corpus``, and run when the corpus is on the machine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.prognostication.export import _score_reference  # noqa: E402
from plugins.prognostication.features import (  # noqa: E402
    FEATURE_NAMES,
    transform_features,
)
from plugins.prognostication.model import DeepSurv  # noqa: E402
from plugins.prognostication.train import prepare_matrix, select_features  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "prognostication_v1.onnx"
METADATA_PATH = MODEL_DIR / "prognostication_v1.json"
CHECKPOINT = (
    REPO_ROOT / "python" / "training_runs" / "prognostication_v2" / "checkpoint.pt"
)
CV_PATH = (
    REPO_ROOT
    / "python"
    / "training_runs"
    / "prognostication_v2"
    / "cross_validation.json"
)

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="prognostication_v1.onnx is not installed"
)
requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.exists(),
    reason="the training checkpoint is not in the repository",
)


def _checkpoint():
    import torch

    return torch.load(CHECKPOINT, map_location="cpu", weights_only=False)


def _metadata() -> dict:
    return json.loads(METADATA_PATH.read_text())


def _patient_table(rows: int = 40) -> np.ndarray:
    """A table of plausible feature values, one row per patient.

    The values are the ones of the cohort: an age in years, a stage
    ordinal, a tumour of a few millilitres and the texture features of
    a real tumour. They do not have to be the values of a real patient -
    what matters is that every column is in the range the model was
    fitted on.
    """
    rng = np.random.default_rng(20261202)
    table = np.zeros((rows, len(FEATURE_NAMES)), dtype=np.float64)

    table[:, FEATURE_NAMES.index("age")] = rng.uniform(35.0, 85.0, rows)
    table[:, FEATURE_NAMES.index("male")] = rng.uniform(0.0, 1.0, rows)
    table[:, FEATURE_NAMES.index("t_stage")] = rng.uniform(1.0, 4.0, rows)
    table[:, FEATURE_NAMES.index("n_stage")] = rng.uniform(0.0, 3.0, rows)
    table[:, FEATURE_NAMES.index("m_stage")] = rng.uniform(0.0, 1.0, rows)
    table[:, FEATURE_NAMES.index("stage_group")] = rng.uniform(0.0, 3.0, rows)
    table[:, FEATURE_NAMES.index("gtv_volume_ml")] = rng.uniform(5.0, 400.0, rows)
    table[:, FEATURE_NAMES.index("gtv_surface_mm2")] = rng.uniform(50.0, 4000.0, rows)
    table[:, FEATURE_NAMES.index("gtv_equiv_diameter_mm")] = rng.uniform(5.0, 90.0, rows)
    table[:, FEATURE_NAMES.index("gtv_cranial_caudal_mm")] = rng.uniform(5.0, 120.0, rows)
    table[:, FEATURE_NAMES.index("gtv_mean_hu")] = rng.uniform(-50.0, 80.0, rows)
    table[:, FEATURE_NAMES.index("gtv_std_hu")] = rng.uniform(5.0, 120.0, rows)
    table[:, FEATURE_NAMES.index("gtv_p10_hu")] = rng.uniform(-150.0, 40.0, rows)
    table[:, FEATURE_NAMES.index("gtv_p90_hu")] = rng.uniform(-20.0, 150.0, rows)
    table[:, FEATURE_NAMES.index("lung_volume_ml")] = rng.uniform(1500.0, 5000.0, rows)
    table[:, FEATURE_NAMES.index("body_volume_ml")] = rng.uniform(8000.0, 25000.0, rows)
    return table


# -- the graph is the checkpoint --------------------------------------------


@requires_model
@requires_checkpoint
def test_the_shipped_graph_is_the_checkpoint_that_was_trained():
    """The ONNX graph must answer exactly like the training checkpoint.

    A graph that was exported from another run, or one whose weights
    were re-initialised, would answer differently - and nothing else in
    the repository would notice, because the corpus is not here.
    """
    import onnxruntime as ort
    import torch

    payload = _checkpoint()
    deep = DeepSurv(
        int(payload["n_features"]),
        hidden=tuple(payload.get("hidden", (32, 16))),
        dropout=float(payload.get("dropout", 0.0)),
    )
    deep.load_state_dict(payload["model_state_dict"])
    deep.eval()
    cox = np.asarray(payload["cox_coefficients"], dtype=np.float64)

    rows = np.random.default_rng(7).normal(
        size=(24, int(payload["n_features"]))
    ).astype(np.float32)

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    with torch.no_grad():
        expected = deep(torch.from_numpy(rows)).cpu().numpy()

    for index, row in enumerate(rows):
        outputs = session.run(None, {name: row[None, :]})
        deep_risk = float(np.asarray(outputs[0]).reshape(-1)[0])
        cox_risk = float(np.asarray(outputs[1]).reshape(-1)[0])
        assert deep_risk == pytest.approx(float(expected[index]), rel=1e-4, abs=1e-4)
        assert cox_risk == pytest.approx(float(row @ cox), rel=1e-4, abs=1e-4)


@requires_model
@requires_checkpoint
def test_the_shipped_graph_answers_with_a_spread():
    """A graph of untrained weights answers with a flat line.

    The fusion head was shipped in exactly that state for a long time:
    the network was there, the risk level was not. A model whose answers
    do not vary with the patient is not a model.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    risks = []
    for shift in (-3.0, 0.0, 3.0):
        row = np.full((1, 7), shift, dtype=np.float32)
        outputs = session.run(None, {name: row})
        risks.append(float(np.asarray(outputs[0]).reshape(-1)[0]))

    assert max(risks) - min(risks) > 1e-3, risks


# -- the two roads ----------------------------------------------------------


@requires_model
@requires_checkpoint
def test_the_runtime_road_and_the_training_road_agree():
    """Compress, select, standardise - the three steps, on both sides.

    The training road is the trainer's own: ``prepare_matrix`` and
    ``select_features``. The runtime road is the sidecar's: the same
    transform for **one** patient, the same columns and the same
    scaling parameters. They must produce the same matrix, or the
    model is scored on numbers it was never fitted on.
    """
    payload = _checkpoint()
    metadata = _metadata()
    indices = [int(i) for i in payload["feature_indices"]]

    table = _patient_table()

    # the training road
    (prepared,), _ = prepare_matrix(table)
    training_matrix = select_features(prepared, indices)

    # the runtime road: the sidecar transforms one patient at a time
    runtime_matrix = np.asarray(
        [transform_features(row) for row in table], dtype=np.float64
    )[:, indices]

    assert np.allclose(training_matrix, runtime_matrix, atol=1e-6)

    # and both sides standardise with the parameters of the same run
    mean = np.asarray(payload["feature_mean"], dtype=np.float64)
    std = np.asarray(payload["feature_std"], dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)

    training_scaled = (training_matrix - mean) / std
    runtime_scaled = (
        runtime_matrix - np.asarray(metadata["feature_mean"], dtype=np.float64)
    ) / np.where(
        np.asarray(metadata["feature_std"], dtype=np.float64) < 1e-8,
        1.0,
        np.asarray(metadata["feature_std"], dtype=np.float64),
    )

    assert np.allclose(training_scaled, runtime_scaled, atol=1e-6)


@requires_model
@requires_checkpoint
def test_the_metadata_belongs_to_the_checkpoint():
    """The numbers that travel with the model are the numbers of the run.

    The mean and the standard deviation of the cohort, the columns the
    model uses and the name of the run: they all come from the same
    checkpoint. A metadata file from another run would scale the patient
    with the wrong statistics, and the graph would be right while the
    answer is wrong.
    """
    payload = _checkpoint()
    metadata = _metadata()

    assert np.allclose(
        np.asarray(payload["feature_mean"], dtype=np.float64),
        np.asarray(metadata["feature_mean"], dtype=np.float64),
    )
    assert np.allclose(
        np.asarray(payload["feature_std"], dtype=np.float64),
        np.asarray(metadata["feature_std"], dtype=np.float64),
    )
    assert [int(i) for i in payload["feature_indices"]] == [
        int(i) for i in metadata["feature_indices"]
    ]
    assert list(payload["feature_names"]) == list(metadata["input"]["features"])
    assert payload["git_commit"] == metadata["training"]["git_commit"]


@requires_model
@requires_checkpoint
def test_the_cohort_the_patient_is_placed_against_is_the_cohort_of_the_run():
    """The reference distribution must come from the same cross-validation.

    The percentile of a patient is the share of the cohort it ranks
    above. The cohort is the **out-of-fold** scores of the run that
    produced the model - every patient scored by a model that did not
    see them. A reference that belonged to another run would place the
    patient in the wrong cohort and the band with it.
    """
    payload = _checkpoint()
    metadata = _metadata()
    reference = metadata.get("score_reference") or {}

    assert reference.get("n_patients") == len(payload["patient_ids"])
    assert len(reference.get("ensemble_scores") or []) == len(payload["patient_ids"])

    recomputed = _score_reference(
        payload.get("cv_summary") or {},
        float(payload.get("ensemble_cox_weight", 0.5)),
    )
    assert recomputed, "the checkpoint carries no out-of-fold scores"
    assert np.allclose(
        np.asarray(recomputed["ensemble_scores"], dtype=np.float64),
        np.asarray(reference["ensemble_scores"], dtype=np.float64),
        atol=1e-6,
    )
    assert recomputed["ensemble_std"] == pytest.approx(
        float(reference["ensemble_std"]), rel=1e-6
    )


@requires_model
@requires_checkpoint
def test_the_cross_validation_of_the_run_is_the_number_of_the_card():
    """The concordance index of the card is the number of the run.

    The card says 0.610 +- 0.045. Those numbers are read out of the
    cross-validation summary of the checkpoint, and the checkpoint is in
    the repository - so the card cannot drift away from the model.
    """
    payload = _checkpoint()
    metadata = _metadata()
    cv = payload.get("cv_summary") or {}

    assert float(cv["ensemble_cindex_mean"]) == pytest.approx(
        float(metadata["training"]["cv_ensemble_cindex"]), rel=1e-9
    )
    assert float(cv["ensemble_cindex_std"]) == pytest.approx(
        float(metadata["training"]["cv_ensemble_cindex_std"]), rel=1e-9
    )
    assert float(cv["ensemble_cindex_mean"]) == pytest.approx(
        float(payload["in_sample_cindex"]), abs=0.2
    )


@requires_checkpoint
def test_the_cross_validation_file_is_the_one_of_the_checkpoint():
    """The committed cross-validation is the one of the committed run."""
    payload = _checkpoint()
    cv = json.loads(CV_PATH.read_text())

    assert float(cv["ensemble_cindex_mean"]) == pytest.approx(
        float((payload.get("cv_summary") or {})["ensemble_cindex_mean"]), rel=1e-9
    )
    folds = cv.get("folds") or []
    assert len(folds) == 5
    assert sum(int(fold["n_test"]) for fold in folds) == len(payload["patient_ids"])
