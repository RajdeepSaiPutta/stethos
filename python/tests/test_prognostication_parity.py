"""Tests for the training/serving parity of the survival model.

The shipped survival model was fitted on **standardised** features and on a
corpus whose skewed features had been compressed logarithmically.  Two
things went wrong between the trainer and the sidecar, and both of them
were invisible to a test that only looked at the shape of the answer:

1. ``transform_features`` compressed the **rows** of the corpus table
   instead of its **columns**: nineteen patients had all forty-nine of
   their features compressed and the other four hundred and three had
   nothing compressed at all, while the sidecar compressed the right
   columns of every patient.

2. The checkpoint stored the mean and the standard deviation of the
   *already standardised* table - which are 0 and 1 - instead of the
   scaling parameters the sidecar needs, so the graph was served raw
   features.  The concordance index of the shipped path was 0.55 where the
   model was worth 0.64.

The tests below hold both ends together.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.prognostication.features import (  # noqa: E402
    FEATURE_NAMES,
    LOG_TRANSFORM_FEATURES,
    transform_features,
)
from plugins.prognostication.model import (  # noqa: E402
    concordance_index,
    scaling_parameters,
    standardise,
)
from plugins.prognostication.train import load_corpus, prepare_matrix  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "prognostication_v1.onnx"
CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="prognostication_v1.onnx is not installed"
)
# The two tests that need the cohort of patients are marked ``corpus``:
# they compare the concordance index of the shipped path with the number
# the checkpoint recorded, and that needs the table of the patients.
#
# The gate on a machine without the corpus is the offline parity file
# (``test_prognostication_parity_offline.py``): it runs the shipped
# graph and the committed training checkpoint over the same rows and
# holds the two roads together.
requires_corpus = pytest.mark.skipif(
    not CORPUS.exists(), reason="the NSCLC corpus is not in the repository"
)

LOG_INDICES = [
    index for index, name in enumerate(FEATURE_NAMES) if name in LOG_TRANSFORM_FEATURES
]


def _table(rows: int = 60) -> np.ndarray:
    """A table of plausible feature values, one row per patient."""
    rng = np.random.default_rng(20261202)
    table = rng.uniform(1.0, 100.0, size=(rows, len(FEATURE_NAMES)))
    # the clinical columns are not skewed and must not be compressed
    for name in ("age", "male", "t_stage", "n_stage", "m_stage", "stage_group"):
        table[:, FEATURE_NAMES.index(name)] = rng.uniform(0.0, 80.0, size=rows)
    return table


# -- the transform ---------------------------------------------------------


def test_the_log_transform_compresses_the_columns_and_not_the_rows():
    """The corpus table must be compressed the way one patient is."""
    table = _table()
    out = transform_features(table)

    for index in LOG_INDICES:
        expected = np.log1p(np.maximum(table[:, index], 0.0))
        assert np.allclose(out[:, index], expected), FEATURE_NAMES[index]

    # every column that is not named must come through untouched
    for index, name in enumerate(FEATURE_NAMES):
        if name in LOG_TRANSFORM_FEATURES:
            continue
        assert np.allclose(out[:, index], table[:, index]), name


def test_one_patient_of_the_table_is_transformed_like_the_patient_alone():
    """The row of a transformed table must equal the transformed row.

    This is the property that was broken: indexing a table with one
    integer takes a row, so the nineteen rows whose index happens to be a
    transformed feature were compressed in full.
    """
    table = _table()
    out = transform_features(table)
    for index in (0, 9, 19, 29, 48, len(table) - 1):
        alone = transform_features(table[index])
        assert np.allclose(out[index], alone), f"row {index}"


def test_the_transform_of_a_short_table_does_not_crash():
    """A table with fewer rows than features used to raise an IndexError."""
    table = _table(rows=5)
    out = transform_features(table)
    assert out.shape == table.shape
    assert np.allclose(out[0], transform_features(table[0]))


# -- the scaling -----------------------------------------------------------


def test_the_scaling_parameters_are_the_statistics_of_the_raw_table():
    table = _table()
    mean, std = scaling_parameters(table)
    assert np.allclose(mean, table.mean(axis=0))
    assert np.allclose(std, table.std(axis=0))

    scaled, = standardise(table)
    assert np.allclose(scaled, (table - mean) / std, atol=1e-6)
    # the scaled table has a mean of 0 - and that is *not* the mean that
    # travels with the model
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-6)
    assert not np.allclose(mean, scaled.mean(axis=0))


def test_the_standardised_table_is_not_the_scaling_parameter():
    """The bug in one line: the mean of the scaled table is 0 and 1.

    A checkpoint that stores the statistics of the scaled table makes the
    sidecar standardise nothing at all.
    """
    table = _table()
    scaled, = standardise(table)
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(scaled.std(axis=0), 1.0, atol=1e-6)


# -- the shipped model -----------------------------------------------------


@requires_model
def test_the_shipped_metadata_carries_the_scaling_parameters():
    """The metadata must hold the cohort's mean and standard deviation."""
    metadata = json.loads((MODEL_DIR / "prognostication_v1.json").read_text())
    mean = np.asarray(metadata["feature_mean"], dtype=np.float64)
    std = np.asarray(metadata["feature_std"], dtype=np.float64)

    assert mean.size == len(metadata["input"]["features"])
    assert std.size == mean.size
    # 0 and 1 are the statistics of an already standardised table: they
    # mean that the sidecar standardises nothing
    assert not np.allclose(mean, 0.0), "the metadata carries no scaling"
    assert not np.allclose(std, 1.0), "the metadata carries no scaling"
    # the first feature is the age of the patient, in years
    assert 30.0 < float(mean[0]) < 90.0
    assert float(std[0]) > 1.0


@requires_model
@pytest.mark.corpus
@requires_corpus
def test_the_shipped_path_scores_the_model_the_way_it_was_fitted():
    """The graph, fed the sidecar's road, must reproduce the checkpoint.

    The concordance index of the shipped path must be the number the
    checkpoint recorded.  It was 0.55 against a recorded 0.64 before the
    transform and the scaling were fixed.
    """
    import onnxruntime as ort

    metadata = json.loads((MODEL_DIR / "prognostication_v1.json").read_text())
    x, time, event, _ = load_corpus(CORPUS)

    (prepared,), _ = prepare_matrix(x)
    indices = [int(i) for i in metadata["feature_indices"]]
    selected = np.asarray(prepared, dtype=np.float64)[:, indices]

    mean = np.asarray(metadata["feature_mean"], dtype=np.float64)
    std = np.asarray(metadata["feature_std"], dtype=np.float64)
    std[std < 1e-8] = 1.0
    scaled = ((selected - mean) / std).astype(np.float32)

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    deep, cox = [], []
    for row in scaled:
        outputs = session.run(None, {name: row[None, :]})
        deep.append(float(outputs[0].reshape(-1)[0]))
        cox.append(float(outputs[1].reshape(-1)[0]))
    deep = np.asarray(deep)
    cox = np.asarray(cox)

    def zscore(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return (values - values.mean()) / (values.std() or 1.0)

    weight = float(metadata.get("ensemble_cox_weight", 0.5))
    ensemble = (1 - weight) * zscore(deep) + weight * zscore(cox)

    cindex = concordance_index(ensemble, time, event)
    # the cross-validated number of the card is the honest estimate; the
    # shipped path has to be at least as good as it
    assert cindex >= 0.58, f"the shipped path scores {cindex:.3f}"
    # and it must reproduce the in-sample number of the checkpoint
    assert abs(cindex - float(metadata["training"]["in_sample_cindex"])) < 0.02


@requires_model
@pytest.mark.corpus
@requires_corpus
def test_the_unstandardised_path_is_worse_than_the_standardised_one():
    """The reason the fix exists, written as a test.

    Feeding the graph the raw features - what the sidecar did before the
    fix - must rank the patients worse than feeding it the features the
    model was fitted on.
    """
    import onnxruntime as ort

    metadata = json.loads((MODEL_DIR / "prognostication_v1.json").read_text())
    x, time, event, _ = load_corpus(CORPUS)

    (prepared,), _ = prepare_matrix(x)
    indices = [int(i) for i in metadata["feature_indices"]]
    selected = np.asarray(prepared, dtype=np.float64)[:, indices]

    mean = np.asarray(metadata["feature_mean"], dtype=np.float64)
    std = np.asarray(metadata["feature_std"], dtype=np.float64)
    std[std < 1e-8] = 1.0

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def ensemble_cindex(matrix: np.ndarray) -> float:
        deep, cox = [], []
        for row in matrix:
            outputs = session.run(None, {name: row[None, :].astype(np.float32)})
            deep.append(float(outputs[0].reshape(-1)[0]))
            cox.append(float(outputs[1].reshape(-1)[0]))

        def zscore(values: list[float]) -> np.ndarray:
            values = np.asarray(values, dtype=np.float64)
            return (values - values.mean()) / (values.std() or 1.0)

        weight = float(metadata.get("ensemble_cox_weight", 0.5))
        combined = (1 - weight) * zscore(deep) + weight * zscore(cox)
        return concordance_index(combined, time, event)

    scaled = ((selected - mean) / std).astype(np.float32)
    assert ensemble_cindex(scaled) > ensemble_cindex(selected.astype(np.float32)) + 0.03
