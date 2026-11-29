"""Tests for the NSCLC survival model and its sidecar plugin.

The ONNX backed tests are skipped when the model is not installed, so the
suite stays green on a fresh clone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.prognostication.features import (  # noqa: E402
    FEATURE_NAMES,
    LOG_TRANSFORM_FEATURES,
    ClinicalRecord,
    CTVolume,
    extract_features,
    feature_vector,
    read_ct_zip,
    read_rtstruct_zip,
    rasterise_contours,
    stage_ordinal,
    transform_features,
)
from plugins.prognostication.model import (  # noqa: E402
    CoxPH,
    DeepSurv,
    concordance_index,
    cox_partial_loss,
    standardise,
)
from plugins.prognostication.plugin import (  # noqa: E402
    PrognosticationPlugin,
    register_prognostication_plugin,
)
from plugins.base.model_manager import ModelManager  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "prognostication_v1.onnx"
RAW_DIR = REPO_ROOT / "data" / "raw" / "nsclc_radiomics"
CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="prognostication_v1.onnx is not installed"
)
requires_raw = pytest.mark.skipif(
    not (RAW_DIR / "LUNG1-001" / "ct.zip").exists(),
    reason="the NSCLC-Radiomics cohort has not been acquired",
)


# -- the survival maths ----------------------------------------------------


def test_concordance_index_of_a_perfect_ranking():
    """A risk score that decreases with the survival time is perfect."""
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.ones(4)
    assert concordance_index(-time, time, event) == pytest.approx(1.0)
    # ... and the opposite ranking is exactly as bad.
    assert concordance_index(time, time, event) == pytest.approx(0.0)


def test_concordance_index_ignores_incomparable_pairs():
    """Two patients that are both censored carry no information."""
    time = np.array([1.0, 2.0])
    event = np.array([0.0, 0.0])
    assert np.isnan(concordance_index(np.array([0.0, 1.0]), time, event))


def test_cox_partial_loss_matches_the_numpy_likelihood():
    """The torch loss and the numpy log likelihood are the same function."""
    import torch

    rng = np.random.RandomState(0)
    x = rng.randn(50, 4)
    time = rng.uniform(1, 100, 50)
    event = (rng.rand(50) > 0.3).astype(float)
    for beta in (np.zeros(4), rng.randn(4)):
        expected = CoxPH._log_partial_likelihood(beta, x, time, event)
        actual = float(
            cox_partial_loss(
                torch.tensor(x @ beta, dtype=torch.float32),
                torch.tensor(time, dtype=torch.float32),
                torch.tensor(event, dtype=torch.float32),
            )
        )
        assert actual == pytest.approx(-expected, abs=1e-2)


def test_cox_ph_recovers_a_known_coefficient():
    """The Newton-Raphson fit finds the coefficient of a synthetic signal."""
    rng = np.random.RandomState(1)
    n = 400
    x = rng.randn(n, 2)
    beta = np.array([1.0, -0.5])
    time = rng.exponential(scale=np.exp(-(x @ beta)))
    event = np.ones(n)

    cox = CoxPH(ridge=1e-8).fit(x, time, event)
    assert cox.coefficients[0] == pytest.approx(1.0, abs=0.2)
    assert cox.coefficients[1] == pytest.approx(-0.5, abs=0.2)
    assert concordance_index(cox.predict_log_risk(x), time, event) > 0.6


def test_deepsurv_is_small():
    """The network stays far below the 5 M trainable-parameter budget."""
    model = DeepSurv(len(FEATURE_NAMES))
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert parameters < 5_000_000
    assert parameters < 20_000


def test_standardise_uses_the_training_statistics():
    rng = np.random.RandomState(2)
    train = rng.randn(100, 3) * 5 + 2
    other = rng.randn(10, 3)
    scaled_train, scaled_other = standardise(train, other)
    assert np.allclose(scaled_train.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(scaled_train.std(axis=0), 1, atol=1e-3)
    # The second array is transformed with the statistics of the first.
    assert np.allclose(scaled_other.mean(axis=0), (other.mean(axis=0) - train.mean(axis=0)) / train.std(axis=0), atol=1e-4)


# -- the features ----------------------------------------------------------


def test_stage_ordinal_mapping():
    assert stage_ordinal("I") == 0.0
    assert stage_ordinal("IIa") == 1.0
    assert stage_ordinal("IIIb") == 2.0
    assert stage_ordinal("IV") == 3.0
    assert stage_ordinal("") == 0.0


def test_transform_features_only_touches_the_logged_features():
    values = {name: 1.0 for name in FEATURE_NAMES}
    raw = feature_vector(values)
    transformed = transform_features(raw)
    for index, name in enumerate(FEATURE_NAMES):
        if name in LOG_TRANSFORM_FEATURES:
            assert transformed[index] == pytest.approx(np.log(2.0))
        else:
            assert transformed[index] == pytest.approx(1.0)


def test_transform_features_is_invariant_to_the_scale_of_the_volume():
    """A tumour that is ten times bigger gets a log, not a linear, feature."""
    values = {name: 0.0 for name in FEATURE_NAMES}
    small = feature_vector(values)
    values["gtv_volume_ml"] = 100.0
    large = feature_vector(values)
    transformed_small = transform_features(small)
    transformed_large = transform_features(large)
    volume_index = FEATURE_NAMES.index("gtv_volume_ml")
    assert transformed_large[volume_index] == pytest.approx(
        np.log1p(100.0)
    )
    assert transformed_small[volume_index] == pytest.approx(0.0)


def test_extract_features_on_a_synthetic_volume():
    """A sphere of soft tissue inside a body of air gives sane features."""
    hu = np.full((30, 64, 64), -1000.0, dtype=np.float32)
    hu[10:20, 20:40, 20:40] = 40.0  # a 10x20x20 box of "tumour"
    hu[5:25, 4:60, 4:60] = 200.0  # a body
    hu[10:20, 20:40, 20:40] = 40.0
    volume = CTVolume(hu=hu, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    mask = np.zeros(hu.shape, dtype=bool)
    mask[10:20, 20:40, 20:40] = True

    record = ClinicalRecord("TEST", 70.0, 1.0, 2.0, 1.0, 0.0, 1.0, 500.0, 1)
    values = extract_features(volume, mask, record)

    assert values["gtv_volume_ml"] == pytest.approx(10.0 * 20 * 20 / 1000.0)
    assert values["gtv_mean_hu"] == pytest.approx(40.0, abs=1.0)
    assert values["gtv_std_hu"] == pytest.approx(0.0, abs=1.0)
    assert values["gtv_cranial_caudal_mm"] == pytest.approx(10.0)
    assert values["gtv_equiv_diameter_mm"] > 0.0
    assert values["age"] == 70.0
    for name in FEATURE_NAMES:
        assert name in values
        assert np.isfinite(values[name])


@requires_raw
def test_reads_a_real_patient():
    """The DICOM reader and the contour rasteriser work on a real case."""
    volume = read_ct_zip(RAW_DIR / "LUNG1-001" / "ct.zip")
    assert volume.hu.ndim == 3
    assert volume.hu.dtype == np.float32
    assert volume.hu.min() < -900  # air
    assert volume.spacing[0] > 0

    contours = read_rtstruct_zip(RAW_DIR / "LUNG1-001" / "rtstruct.zip")
    assert "GTV-1" in contours
    mask = rasterise_contours(contours, volume)
    assert mask.any()
    # The tumour is inside the CT volume.
    assert mask.sum() < mask.size


# -- the plugin ------------------------------------------------------------


@requires_model
def test_plugin_scores_a_synthetic_patient():
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = PrognosticationPlugin(model_key="prognostication_v1", model_manager=manager)
    plugin.load_model()

    hu = np.full((30, 64, 64), -1000.0, dtype=np.float32)
    hu[5:25, 4:60, 4:60] = 200.0
    hu[10:20, 20:40, 20:40] = 40.0

    output = plugin.run_inference(
        InferenceInput(
            modality="prognostication",
            data_path="memory",
            data=hu,
            options={"age": 72, "gender": "male", "stage": "IIIb", "t_stage": 2, "n_stage": 1},
        )
    )
    assert output.success, output.error
    results = output.results
    assert np.isfinite(results["risk_score"])
    assert results["risk_band"] in {"low", "intermediate", "high"}
    assert "1_year" in results["survival_probability"]
    for value in results["survival_probability"].values():
        assert 0.0 <= value <= 1.0
    assert "concordance index" in results["clinical_note"]


@requires_model
def test_a_missing_age_is_imputed_and_not_zero():
    """A patient without an age gets the training median, never a zero."""
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = PrognosticationPlugin(model_key="prognostication_v1", model_manager=manager)
    plugin.load_model()

    hu = np.full((30, 64, 64), -1000.0, dtype=np.float32)
    hu[5:25, 4:60, 4:60] = 200.0

    output = plugin.run_inference(
        InferenceInput(
            modality="prognostication",
            data_path="memory",
            data=hu,
            options={"gender": "male", "stage": "IIIb"},
        )
    )
    assert output.success, output.error
    assert output.results["age"] > 30.0, "the age was imputed with the cohort median"


@requires_model
def test_the_model_uses_the_selected_feature_set():
    """The ONNX graph takes the seven selected features, not the whole table."""
    import json

    metadata = json.loads((MODEL_DIR / "prognostication_v1.json").read_text())
    assert metadata["input"]["features"] == [
        "age",
        "stage_group",
        "gtv_volume_ml",
        "gtv_equiv_diameter_mm",
        "gtv_mean_hu",
        "gtv_p10_hu",
        "gtv_sphericity",
    ]
    assert len(metadata["feature_indices"]) == len(metadata["input"]["features"])
    assert len(metadata["all_feature_names"]) > len(metadata["input"]["features"])
    assert metadata["impute_medians"], "the medians travel with the model"
    assert metadata["impute_medians"]["age"] > 30.0
    # The cross-validated numbers are part of the card.
    assert 0.4 < metadata["training"]["cv_ensemble_cindex"] < 0.8
    assert metadata["training"]["cv_ensemble_cindex_std"] > 0.0


@requires_model
def test_plugin_is_registered():
    from plugins.base import registry

    plugin = register_prognostication_plugin(model_key="prognostication_v1")
    assert plugin is not None
    assert registry.get("prognostication") is plugin
    assert plugin.metadata.name == "prognostication"
    assert plugin.lazy is True


@requires_model
def test_the_onnx_metadata_carries_the_model_card():
    import json

    metadata = json.loads((MODEL_DIR / "prognostication_v1.json").read_text())
    assert metadata["training"]["dataset"] == "TCIA NSCLC-Radiomics (Lung1)"
    assert metadata["training"]["license"] == "CC BY-NC 3.0"
    assert metadata["training"]["cv_ensemble_cindex"] is not None
    assert metadata["feature_mean"]
    assert metadata["cox_baseline_times"]
    assert metadata["limitations"]
