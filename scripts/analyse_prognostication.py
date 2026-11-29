"""Diagnostic: where does the prognostic signal live?

    python scripts/analyse_prognostication.py

Fits the Cox model on several feature subsets with the same 5-fold protocol
and prints the univariate concordance index of every feature. It is the
tool that decides which feature set the shipped model uses - no number is
taken on faith.
"""

from __future__ import annotations

import sys
from typing import List
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.prognostication.features import FEATURE_NAMES  # noqa: E402
from plugins.prognostication.model import CoxPH, concordance_index, standardise  # noqa: E402
from plugins.prognostication.train import (  # noqa: E402
    load_corpus,
    make_folds,
    prepare_matrix,
)

CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"


def cv_cindex(x, time, event, folds, ridge=1.0) -> float:
    """The cross-validated concordance index of one feature set.

    ``x`` is the **full** feature table; the columns of the feature set are
    selected after the imputation and the transform, so the statistics
    always come from the training fold.
    """
    scores = []
    for test_index in folds:
        train_mask = np.ones(len(time), dtype=bool)
        train_mask[test_index] = False
        (full_train, full_test), _ = prepare_matrix(x[train_mask], x[test_index])
        x_train = full_train[:, _COLUMNS]
        x_test = full_test[:, _COLUMNS]
        x_train_s, x_test_s = standardise(x_train, x_test)
        cox = CoxPH(ridge=ridge).fit(x_train_s, time[train_mask], event[train_mask])
        scores.append(
            concordance_index(
                cox.predict_log_risk(x_test_s), time[test_index], event[test_index]
            )
        )
    return float(np.mean(scores)), scores


#: The columns of the feature set that is being evaluated (set by the caller).
_COLUMNS: List[int] = []


def main() -> int:
    x, time, event, _ = load_corpus(CORPUS)
    folds = make_folds(len(time), 5, 42)

    print(f"{len(time)} patients, {int(event.sum())} events")
    print(f"{len(FEATURE_NAMES)} features\n")

    groups = {
        "all": list(range(len(FEATURE_NAMES))),
        "no histology": [
            index
            for index, name in enumerate(FEATURE_NAMES)
            if not name.startswith("hist_")
        ],
        "clinical only": [
            index
            for index, name in enumerate(FEATURE_NAMES)
            if name
            in {
                "age",
                "male",
                "t_stage",
                "n_stage",
                "m_stage",
                "stage_group",
                "hist_squamous",
                "hist_adenocarcinoma",
                "hist_large_cell",
            }
        ],
        "imaging only": [
            index
            for index, name in enumerate(FEATURE_NAMES)
            if name
            not in {
                "age",
                "male",
                "t_stage",
                "n_stage",
                "m_stage",
                "stage_group",
                "hist_squamous",
                "hist_adenocarcinoma",
                "hist_large_cell",
            }
        ],
        # The clinically motivated sets: they are chosen **before** the data
        # is looked at, so their cross-validation number is honest.
        "a priori small": [
            "age",
            "stage_group",
            "gtv_volume_ml",
            "gtv_mean_hu",
        ],
        "a priori medium": [
            "age",
            "male",
            "stage_group",
            "hist_squamous",
            "gtv_volume_ml",
            "gtv_surface_mm2",
            "gtv_mean_hu",
            "gtv_std_hu",
            "lung_volume_ml",
            "lung_mean_hu",
        ],
        "a priori tumour": [
            "age",
            "stage_group",
            "gtv_volume_ml",
            "gtv_equiv_diameter_mm",
            "gtv_mean_hu",
            "gtv_p10_hu",
            "gtv_sphericity",
        ],
    }

    for label, columns in groups.items():
        if isinstance(columns[0], str):
            columns = [FEATURE_NAMES.index(name) for name in columns]
        global _COLUMNS
        _COLUMNS = list(columns)
        ridges = (1.0, 10.0, 30.0, 100.0)
        if label == "a priori tumour":
            # The grid is extended for the set that is actually shipped, to
            # make sure the optimum is not at the edge of the grid.
            ridges = (1.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
        for ridge in ridges:
            mean, scores = cv_cindex(x, time, event, folds, ridge)
            print(
                f"{label:>14} ridge {ridge:>6}: c-index {mean:.4f} "
                f"(folds {[round(s, 3) for s in scores]})"
            )
        print()

    print("univariate concordance index (the whole cohort):")
    ranked = []
    for index, name in enumerate(FEATURE_NAMES):
        column = x[:, index]
        column = np.where(np.isnan(column), np.nanmedian(column), column)
        cindex = concordance_index(column, time, event)
        ranked.append((abs(cindex - 0.5), cindex, name))
    ranked.sort(reverse=True)
    for _, cindex, name in ranked[:20]:
        print(f"  {name:<28} {cindex:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
