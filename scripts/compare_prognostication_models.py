"""Diagnostic: does the DeepSurv network add anything to the Cox model?

    python scripts/compare_prognostication_models.py

The same 5-fold protocol as the trainer, on the **selected** feature set
(the seven established prognostic factors). The script prints the
concordance index of the Cox model, of the network and of their
combination for every weight, so the shipped ensemble is a decision, not a
guess.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.prognostication.features import FEATURE_NAMES  # noqa: E402
from plugins.prognostication.model import (  # noqa: E402
    CoxPH,
    concordance_index,
    standardise,
)
from plugins.prognostication.train import (  # noqa: E402
    ENSEMBLE_WEIGHTS,
    load_corpus,
    make_folds,
    prepare_matrix,
    train_deepsurv,
)

CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"
SELECTED = [
    "age",
    "stage_group",
    "gtv_volume_ml",
    "gtv_equiv_diameter_mm",
    "gtv_mean_hu",
    "gtv_p10_hu",
    "gtv_sphericity",
]
RIDGE = 100.0


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    spread = float(values.std())
    if spread < 1e-12:
        return np.zeros_like(values)
    return (values - float(values.mean())) / spread


def main() -> int:
    x, time, event, _ = load_corpus(CORPUS)
    columns = [FEATURE_NAMES.index(name) for name in SELECTED]
    folds = make_folds(len(time), 5, 42)

    cox_scores = []
    deep_scores = []
    ensemble = {weight: [] for weight in ENSEMBLE_WEIGHTS}

    for index, test_index in enumerate(folds):
        train_mask = np.ones(len(time), dtype=bool)
        train_mask[test_index] = False
        (full_train, full_test), _ = prepare_matrix(x[train_mask], x[test_index])
        x_train = full_train[:, columns]
        x_test = full_test[:, columns]

        rng = np.random.RandomState(42 + index)
        order = rng.permutation(len(time[train_mask]))
        n_valid = max(10, int(len(order) * 0.2))
        valid_index, train_index = order[:n_valid], order[n_valid:]
        inner_train, inner_valid = standardise(
            x_train[train_index], x_train[valid_index]
        )
        model, info = train_deepsurv(
            inner_train,
            time[train_mask][train_index],
            event[train_mask][train_index],
            inner_valid,
            time[train_mask][valid_index],
            event[train_mask][valid_index],
            epochs=300,
            seed=42 + index,
            hidden=(32, 16),
            dropout=0.2,
            learning_rate=0.005,
            weight_decay=1e-3,
            batch_size=len(inner_train),
            log_every=1000,
        )
        model.eval()
        x_train_s, x_test_s = standardise(x_train, x_test)
        with torch.no_grad():
            deep_risk = model(torch.from_numpy(x_test_s.astype(np.float32))).numpy()
        cox = CoxPH(ridge=RIDGE).fit(
            x_train_s, time[train_mask], event[train_mask]
        )
        cox_risk = cox.predict_log_risk(x_test_s)

        cox_cindex = concordance_index(cox_risk, time[test_index], event[test_index])
        deep_cindex = concordance_index(deep_risk, time[test_index], event[test_index])
        cox_scores.append(cox_cindex)
        deep_scores.append(deep_cindex)
        for weight in ENSEMBLE_WEIGHTS:
            combined = (1.0 - weight) * _zscore(deep_risk) + weight * _zscore(cox_risk)
            ensemble[weight].append(
                concordance_index(combined, time[test_index], event[test_index])
            )
        print(
            f"fold {index + 1}: cox {cox_cindex:.4f} | deep {deep_cindex:.4f} "
            f"(best epoch {info['best_epoch']})"
        )

    print()
    print(f"cox      : {np.mean(cox_scores):.4f} +- {np.std(cox_scores):.4f}")
    print(f"deep     : {np.mean(deep_scores):.4f} +- {np.std(deep_scores):.4f}")
    for weight in ENSEMBLE_WEIGHTS:
        scores = ensemble[weight]
        print(
            f"ensemble (cox weight {weight:>4}): {np.mean(scores):.4f} "
            f"+- {np.std(scores):.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
