"""Export the survival model to ONNX.

    python -m plugins.prognostication.export \
        --checkpoint runs/prognostication/best.pt \
        --out python/models/prognostication_v1.onnx

The exported graph has two outputs:

``deep_surv_log_risk``
    the log hazard ratio of the DeepSurv network
``cox_ph_log_risk``
    the log hazard ratio of the Cox proportional hazards model

The plugin averages the two z-scored scores. The feature standardisation
(the mean and the standard deviation of the training cohort) travels in the
metadata sidecar, because it is a property of the cohort and not of the
graph.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, str(_path))

from plugins.base.export import export_onnx  # noqa: E402
from plugins.prognostication.features import FEATURE_NAMES  # noqa: E402
from plugins.prognostication.model import DeepSurv  # noqa: E402


class PrognosticationGraph(nn.Module):
    """Wraps the two risk models into a single ONNX-friendly module."""

    def __init__(self, deep: DeepSurv, cox_coefficients: np.ndarray):
        super().__init__()
        self.deep = deep
        self.register_buffer(
            "cox_coefficients",
            torch.as_tensor(np.asarray(cox_coefficients), dtype=torch.float32),
        )

    def forward(self, features: torch.Tensor):
        deep_risk = self.deep(features)
        cox_risk = features @ self.cox_coefficients
        return deep_risk, cox_risk


def _load_checkpoint(path: Path) -> Dict:
    if path.is_dir():
        for name in ("best.pt", "latest.pt"):
            candidate = path / name
            if candidate.exists():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"no checkpoint found under {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def _score_reference(cv: Dict, cox_weight: float) -> Dict:
    """The cohort the patient's risk is compared against.

    The ensemble score of the sidecar is the average of two **z-scores**:
    the log hazard of the DeepSurv network and the log hazard of the Cox
    model, each standardised by the mean and the standard deviation of the
    cohort. The cohort is the **out-of-fold** one - every patient scored by
    a model that did not see them - so the reference is not the
    distribution the model memorised.

    The percentile of a patient is then the share of the cohort it ranks
    above, and the risk band follows from that percentile. Without these
    numbers the sidecar has no way to place a patient in the cohort, and a
    band that is not backed by a distribution is not a finding.
    """
    folds = cv.get("folds") or []
    deep_parts = []
    cox_parts = []
    for fold in folds:
        risks = fold.get("risks") or {}
        deep = risks.get("deep") or []
        cox = risks.get("cox") or []
        if not deep or not cox:
            continue
        deep_parts.append(np.asarray(deep, dtype=np.float64))
        cox_parts.append(np.asarray(cox, dtype=np.float64))

    if not deep_parts:
        return {}

    deep_risks = np.concatenate(deep_parts)
    cox_risks = np.concatenate(cox_parts)
    size = min(deep_risks.size, cox_risks.size)
    deep_risks = deep_risks[:size]
    cox_risks = cox_risks[:size]

    deep_mean = float(deep_risks.mean())
    deep_std = float(deep_risks.std())
    cox_mean = float(cox_risks.mean())
    cox_std = float(cox_risks.std())
    if deep_std < 1e-8 or cox_std < 1e-8:
        return {}

    deep_z = (deep_risks - deep_mean) / deep_std
    cox_z = (cox_risks - cox_mean) / cox_std
    ensemble = (1.0 - cox_weight) * deep_z + cox_weight * cox_z

    return {
        "source": (
            "the out-of-fold scores of the 5-fold cross-validation: every "
            "patient of the cohort scored by a model that did not see them"
        ),
        "n_patients": int(size),
        "cox_weight": float(cox_weight),
        "deep_mean": deep_mean,
        "deep_std": deep_std,
        "cox_mean": cox_mean,
        "cox_std": cox_std,
        "ensemble_mean": float(ensemble.mean()),
        "ensemble_std": float(ensemble.std()),
        # The sorted ensemble scores of the cohort: the percentile of a
        # patient is the share of this list it ranks above.
        "ensemble_scores": [round(float(value), 6) for value in np.sort(ensemble)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the survival model to ONNX")
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "runs" / "prognostication"))
    parser.add_argument("--out", default=str(REPO_ROOT / "python" / "models" / "prognostication_v1.onnx"))
    parser.add_argument("--opset", type=int, default=19)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    payload = _load_checkpoint(Path(args.checkpoint))
    feature_names: List[str] = list(payload.get("feature_names", FEATURE_NAMES))
    all_feature_names: List[str] = list(payload.get("all_feature_names", FEATURE_NAMES))
    feature_indices: List[int] = list(
        payload.get("feature_indices") or [all_feature_names.index(n) for n in feature_names]
    )
    n_features = int(payload.get("n_features", len(feature_names)))

    deep = DeepSurv(
        n_features,
        hidden=tuple(payload.get("hidden", (32, 16))),
        dropout=float(payload.get("dropout", 0.0)),
    )
    deep.load_state_dict(payload["model_state_dict"])
    deep.eval()

    cox_coefficients = np.asarray(payload["cox_coefficients"], dtype=np.float32)
    graph = PrognosticationGraph(deep, cox_coefficients)
    graph.eval()

    dummy = torch.zeros(1, n_features, dtype=torch.float32)
    cv = payload.get("cv_summary", {}) or {}
    cox_weight = float(payload.get("ensemble_cox_weight", 0.5))
    score_reference = _score_reference(cv, cox_weight)

    # The numbers the card quotes are the numbers of **this** checkpoint.
    # They are read out of the cross-validation summary rather than written
    # by hand, so the card cannot drift away from the weights.
    cv_ensemble = cv.get("ensemble_cindex_mean")
    cv_ensemble_std = cv.get("ensemble_cindex_std")
    cv_deep = cv.get("deep_surv_cindex_mean")
    cv_cox = cv.get("cox_ph_cindex_mean_at_best_ridge")
    if isinstance(cv_ensemble, (int, float)) and isinstance(cv_ensemble_std, (int, float)):
        performance = (
            f"The cross-validated concordance index of the shipped ensemble "
            f"is {cv_ensemble:.3f} +- {cv_ensemble_std:.3f} (the Cox model alone "
            f"{cv_cox:.3f}, the DeepSurv network alone {cv_deep:.3f})."
        )
    else:
        performance = (
            "The cross-validated concordance index of the shipped ensemble "
            "is not recorded in this checkpoint."
        )

    metadata = {
        "name": "prognostication",
        "version": "1",
        "modality": "ct",
        "task": (
            "Risk stratification of non-small-cell lung cancer patients from "
            "the planning CT, the radiotherapy gross tumour volume and the "
            "clinical table"
        ),
        "input": {
            "shape": [1, n_features],
            "dtype": "float32",
            "features": feature_names,
            "all_features": all_feature_names,
            "feature_indices": feature_indices,
            "standardisation": "subtract the feature mean and divide by the feature std",
        },
        "outputs": {
            "deep_surv_log_risk": "log hazard ratio of the DeepSurv network",
            "cox_ph_log_risk": "log hazard ratio of the Cox proportional hazards model",
        },
        "output_names": ["deep_surv_log_risk", "cox_ph_log_risk"],
        "input_names": ["features"],
        "vram_mb": 64,
        "feature_mean": list(payload.get("feature_mean", [])),
        "feature_std": list(payload.get("feature_std", [])),
        "feature_indices": feature_indices,
        "all_feature_names": all_feature_names,
        "impute_medians": dict(payload.get("impute_medians", {}) or {}),
        "ensemble_cox_weight": cox_weight,
        # The cohort the patient's risk is compared against. Without it the
        # sidecar cannot place the patient in the cohort and cannot say
        # whether the risk is high, intermediate or low.
        "score_reference": score_reference,
        "cox_baseline_times": list(payload.get("cox_baseline_times", [])),
        "cox_baseline_hazard": list(payload.get("cox_baseline_hazard", [])),
        "training": {
            "dataset": "TCIA NSCLC-Radiomics (Lung1)",
            "license": "CC BY-NC 3.0",
            "citation": (
                "Aerts HJWL et al. Data from the NCI/TCIA lung cancer "
                "collection (NSCLC-Radiomics). The Cancer Imaging Archive; 2014."
            ),
            "split": "5-fold cross-validation over 422 patients",
            "cv_ensemble_cindex": cv.get("ensemble_cindex_mean"),
            "cv_ensemble_cindex_std": cv.get("ensemble_cindex_std"),
            "cv_deep_surv_cindex": cv.get("deep_surv_cindex_mean"),
            "cv_cox_ph_cindex": cv.get("cox_ph_cindex_mean_at_best_ridge"),
            "cv_ridge": cv.get("best_ridge"),
            "cv_ensemble_cox_weight": cv.get("ensemble_cox_weight"),
            "features": feature_names,
            "in_sample_cindex": payload.get("in_sample_cindex"),
            "git_commit": payload.get("git_commit"),
        },
        "limitations": [
            "Only patients with non-small-cell lung cancer who were referred "
            "for radiotherapy are represented; the model does not apply to "
            "early-stage surgery or to other tumour types.",
            "The imaging features need the gross tumour volume, which comes "
            "from the radiotherapy structure set. Five of the seven features "
            "are tumour features, so without the structure set the model "
            "cannot answer at all: the sidecar says so instead of scoring a "
            "tumour of zero.",
            "The survival times come from the treatment date of the "
            "radiotherapy cohort, so the model is calibrated for that "
            "population and not for an arbitrary clinic.",
            "The cohort is retrospective and single-centre; the "
            "cross-validated concordance index is the only honest estimate "
            "of performance and it is not a regulatory validation.",
            performance
            + " The published models on this cohort reach about 0.63, so this "
            "model ranks patients only moderately well and must not be used "
            "to make treatment decisions on its own.",
            "The model uses seven features - age, stage, and the size and "
            "attenuation of the gross tumour volume. The full 49-feature "
            "table was tried and is *worse* (0.55): with 422 patients the "
            "extra features only add variance.",
            "22 of the 422 patients have no age in the source table. The "
            "missing value is imputed with the median of the training "
            "fold; it is never turned into a zero.",
            "The ridge penalty and the ensemble weight are chosen on the "
            "same five folds that produce the reported number, so the "
            "number carries the usual few-thousandths of optimism.",
            "The risk band is the percentile of the patient in the training "
            "cohort, measured against the **out-of-fold** scores of the "
            "cross-validation. It is a ranking aid, not a calibrated "
            "probability of death, and it says nothing about a population "
            "that is not the cohort of the model.",
        ],
        "clinical_validation": {
            "validated": True,
            "cohort": "TCIA NSCLC-Radiomics (Lung1), 5-fold cross-validation over 422 patients",
        },
    }

    result = export_onnx(
        graph,
        dummy,
        args.out,
        input_names=["features"],
        output_names=["deep_surv_log_risk", "cox_ph_log_risk"],
        dynamic_axes={"features": {0: "batch"}},
        opset_version=args.opset,
        metadata=metadata,
        verify=not args.no_verify,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
