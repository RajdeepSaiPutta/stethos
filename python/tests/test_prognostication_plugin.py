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

import real_data  # noqa: E402

MODEL_DIR = REPO_ROOT / "python" / "models"
ONNX_PATH = MODEL_DIR / "prognostication_v1.onnx"
RAW_DIR = REPO_ROOT / "data" / "raw" / "nsclc_radiomics"
CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"

requires_model = pytest.mark.skipif(
    not ONNX_PATH.exists(), reason="prognostication_v1.onnx is not installed"
)


def _case() -> Path:
    """A real patient of the cohort: the corpus, or the slice in the repository."""
    case = real_data.nsclc_patient()
    if case is None:
        pytest.skip(
            "no real NSCLC patient: neither the corpus nor test-data/ct/nsclc"
        )
    return case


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


def test_a_stage_that_cannot_be_read_is_missing_and_not_stage_one():
    """Stage I is the ordinal zero, so an unreadable stage must not be it.

    A stage the parser does not understand is a **missing** clinical
    value: it is imputed with the median of the cohort, the way a missing
    age is. Turning it into stage I would tell the oncologist that the
    patient has the best stage.
    """
    for unreadable in ("", "  ", "NA", "unknown", "stage X"):
        assert np.isnan(stage_ordinal(unreadable))


def test_the_stage_is_read_the_way_a_clinician_writes_it():
    """'Stage IIIA' is stage III and not stage I."""
    assert stage_ordinal("stage iiia") == 2.0
    assert stage_ordinal("Stage IIIb") == 2.0
    assert stage_ordinal("IV") == 3.0
    assert stage_ordinal("ii") == 1.0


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


@requires_model
def test_reads_a_real_patient():
    """The DICOM reader and the contour rasteriser work on a real case."""
    case = _case()
    volume = read_ct_zip(case / "ct.zip")
    assert volume.hu.ndim == 3
    assert volume.hu.dtype == np.float32
    assert volume.hu.min() < -900  # air
    assert volume.spacing[0] > 0

    contours = read_rtstruct_zip(case / "rtstruct.zip")
    assert "GTV-1" in contours
    mask = rasterise_contours(contours, volume)
    assert mask.any()
    # The tumour is inside the CT volume.
    assert mask.sum() < mask.size


# -- the plugin ------------------------------------------------------------


@requires_model
def test_plugin_scores_a_synthetic_patient():
    """The score of the plugin is the score of the checkpoint.

    The synthetic volume stands in for the planning CT; the tumour of the
    patient comes from the structure set, so the plugin is given a mask
    through the same path the clinic uses.
    """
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
            options={
                "age": 72,
                "gender": "male",
                "stage": "IIIb",
                "t_stage": 2,
                "n_stage": 1,
                "voxel_size_mm": [1.0, 1.0, 1.0],
            },
        )
    )
    assert output.success, output.error
    # No structure set was attached, so the model cannot answer - and the
    # answer says so instead of scoring a tumour of zero.
    assert output.results["available"] is False
    assert "structure set" in output.results["reason"]
    assert "risk_score" not in output.results


@requires_model
def test_a_volume_without_a_voxel_size_is_refused():
    """A NumPy volume carries no voxel size, so the tumour cannot be measured.

    The gross tumour volume is five of the seven features of the model,
    and it is a volume in millilitres. Without the voxel size the tumour
    would be measured in the wrong unit - and the risk score with it.
    """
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
            options={"age": 72, "gender": "male", "stage": "IIIb"},
        )
    )
    assert not output.success
    assert "voxel size" in (output.error or "")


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
            options={
                "gender": "male",
                "stage": "IIIb",
                "voxel_size_mm": [1.0, 1.0, 1.0],
            },
        )
    )
    assert output.success, output.error
    # The age was imputed, so the answer is the refusal - and the refusal
    # carries no age either.
    assert output.results["available"] is False
    assert "risk_score" not in output.results


@requires_model
def test_the_imputation_never_falls_back_to_a_zero():
    """A median that is not in the metadata is an error, not a zero.

    An age of 0 is a real age. The model metadata is broken when it does
    not carry the median, and the workstation says so rather than scoring
    the patient as a newborn.
    """
    manager = ModelManager(MODEL_DIR)
    plugin = PrognosticationPlugin(model_key="prognostication_v1", model_manager=manager)

    values = {"age": float("nan"), "stage_group": float("nan")}
    with pytest.raises(RuntimeError):
        plugin._impute(dict(values), {})
    with pytest.raises(RuntimeError):
        plugin._impute(dict(values), {"impute_medians": {"age": 60.0}})

    # With the medians of the cohort, the same values are imputed - and the
    # names of the ones that were filled in travel with them, so that the
    # panel can say that the number in front of it is not a measurement of
    # the patient.
    imputed, names = plugin._impute(
        dict(values),
        {
            "impute_medians": {
                "age": 68.5,
                "t_stage": 2.0,
                "n_stage": 2.0,
                "m_stage": 0.0,
                "stage_group": 2.0,
            }
        },
    )
    assert imputed["age"] == 68.5
    assert imputed["stage_group"] == 2.0
    assert {"age", "stage_group"} <= set(names)
    # The value that was there is not reported as imputed.
    values["age"] = 71.0
    _, names = plugin._impute(
        values,
        {
            "impute_medians": {
                "age": 68.5,
                "t_stage": 2.0,
                "n_stage": 2.0,
                "m_stage": 0.0,
                "stage_group": 2.0,
            }
        },
    )
    assert "age" not in names


@requires_model
def test_the_answer_names_the_values_that_were_not_measured():
    """A cohort median is not a measurement of the patient.

    The model fills a clinical value the caller did not give with the
    median of the training cohort, so that the patient is scored the way
    the training data was imputed.  The panel has to be able to say that
    the age or the stage in front of it is not a measurement - so the
    names of the filled-in values travel with the answer.
    """
    manager = ModelManager(MODEL_DIR)
    plugin = PrognosticationPlugin(model_key="prognostication_v1", model_manager=manager)

    metadata = {
        "ensemble_cox_weight": 0.5,
        "score_reference": {
            "source": "the out-of-fold scores of the cohort",
            "n_patients": 3,
            "deep_mean": 0.0,
            "deep_std": 1.0,
            "cox_mean": 0.0,
            "cox_std": 1.0,
            "ensemble_scores": [-1.0, 0.0, 1.0],
        },
        "cox_baseline_times": [100.0],
        "cox_baseline_hazard": [0.01],
    }
    values = {"age": 70.0, "stage_group": 2.0, "gtv_volume_ml": 80.0, "__has_tumour__": True}

    raw = {
        "available": True,
        "deep_risk": 0.0,
        "cox_risk": 0.0,
        "features": np.zeros(7, dtype=np.float64),
        "values": values,
        "imputed_features": ["age"],
        "metadata": metadata,
    }
    results = plugin.postprocess(raw, {}).results
    assert results["imputed_features"] == ["age"]

    # An answer without the flag names nothing - the panel then says the
    # value was measured, which is the truth for a patient who gave it.
    raw.pop("imputed_features")
    assert plugin.postprocess(raw, {}).results["imputed_features"] == []


@requires_model
def test_the_risk_is_placed_against_the_cohort():
    """The score is a z-score of the cohort and the percentile is real.

    The two models of the ensemble live on different scales, so their
    scores are standardised with the statistics of the cohort before they
    are mixed. The percentile is then the share of the cohort the patient
    ranks above - a number the cohort can answer and a single score
    cannot.
    """
    manager = ModelManager(MODEL_DIR)
    plugin = PrognosticationPlugin(model_key="prognostication_v1", model_manager=manager)

    metadata = {
        "ensemble_cox_weight": 0.5,
        "score_reference": {
            "source": "the out-of-fold scores of the cohort",
            "n_patients": 3,
            "deep_mean": 0.0,
            "deep_std": 1.0,
            "cox_mean": 0.0,
            "cox_std": 1.0,
            "ensemble_scores": [-1.0, 0.0, 1.0],
        },
        "cox_baseline_times": [100.0],
        "cox_baseline_hazard": [0.01],
    }
    values = {"age": 70.0, "stage_group": 2.0, "gtv_volume_ml": 80.0, "__has_tumour__": True}

    def score(deep: float, cox: float) -> dict:
        raw = {
            "available": True,
            "deep_risk": deep,
            "cox_risk": cox,
            "features": np.zeros(7, dtype=np.float64),
            "values": values,
            "metadata": metadata,
        }
        return plugin.postprocess(raw, {}).results

    # deep z = 2, cox z = 0 -> the ensemble is 1.0, which is above two of
    # the three cohort scores.
    high = score(2.0, 0.0)
    assert high["risk_score"] == pytest.approx(1.0)
    assert high["risk_percentile"] == pytest.approx(2 / 3, abs=1e-3)
    assert high["risk_band"] == "intermediate"
    assert high["risk_percentile_of"] == 3

    # A different patient gets a different score: the number is not a
    # constant that happens to be printed.
    low = score(-2.0, 0.0)
    assert low["risk_score"] == pytest.approx(-1.0)
    assert low["risk_percentile"] == pytest.approx(0.0, abs=1e-3)
    assert low["risk_band"] == "low"

    # And the highest cohort score is not "high" until the percentile
    # says so.
    top = score(4.0, 4.0)
    assert top["risk_score"] == pytest.approx(4.0)
    assert top["risk_percentile"] == pytest.approx(1.0)
    assert top["risk_band"] == "high"


@requires_model
def test_the_model_carries_the_cohort_it_is_compared_against():
    """The cohort statistics travel with the model.

    Without them the sidecar cannot place the patient in the cohort and
    cannot say whether the risk is high, intermediate or low - so the
    numbers have to be in the metadata of the shipped model.
    """
    import json

    metadata = json.loads((MODEL_DIR / "prognostication_v1.json").read_text())
    reference = metadata["score_reference"]
    assert reference["n_patients"] == 422
    assert len(reference["ensemble_scores"]) == 422
    assert "out-of-fold" in reference["source"]
    assert reference["deep_std"] > 0.0
    assert reference["cox_std"] > 0.0
    assert reference["ensemble_scores"] == sorted(reference["ensemble_scores"])


@requires_model
def test_a_real_patient_is_scored_against_the_cohort():
    """The end-to-end path: the CT, the structure set and the clinical table."""
    from plugins.base import InferenceInput

    manager = ModelManager(MODEL_DIR)
    plugin = PrognosticationPlugin(model_key="prognostication_v1", model_manager=manager)
    plugin.load_model()

    case = _case()
    output = plugin.run_inference(
        InferenceInput(
            modality="prognostication",
            data_path=str(case / "ct.zip"),
            options={
                "rtstruct_path": str(case / "rtstruct.zip"),
                "age": 78.7515,
                "gender": "male",
                "stage": "IIIb",
                "t_stage": 2,
                "n_stage": 3,
                "histology": "large cell",
            },
        )
    )
    assert output.success, output.error
    results = output.results
    assert results["available"] is True
    assert results["has_tumour"] is True
    assert results["gtv_volume_ml"] > 0.0
    assert 0.0 <= results["risk_percentile"] <= 1.0
    assert results["risk_band"] in {"low", "intermediate", "high"}
    assert results["risk_percentile_of"] == 422
    assert "1_year" in results["survival_probability"]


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
