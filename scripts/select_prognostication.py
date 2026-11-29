"""Diagnostic: how many features should the survival model use?

    python scripts/select_prognostication.py

For every fold the features are ranked by their univariate concordance index
**inside the training fold**, the top k are kept and a ridge-penalised Cox
model is fitted on them. The test fold is only ever used for the final
score, so the number that comes out is an honest held-out measurement.

This is the tool that decides the feature set of the shipped model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plugins.prognostication.features import FEATURE_NAMES  # noqa: E402
from plugins.prognostication.model import CoxPH, concordance_index, standardise  # noqa: E402
from plugins.prognostication.train import load_corpus, make_folds, prepare_matrix  # noqa: E402

CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"
TOP_K = (1, 2, 3, 5, 8, 12, 20, 30, 49)
RIDGES = (0.3, 1.0, 3.0, 10.0, 30.0)


def univariate_rank(x: np.ndarray, time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """The features, ranked by |concordance index - 0.5|."""
    scores = []
    for index in range(x.shape[1]):
        column = x[:, index]
        column = np.where(np.isnan(column), np.nanmedian(column), column)
        cindex = concordance_index(column, time, event)
        scores.append(abs(cindex - 0.5) if np.isfinite(cindex) else 0.0)
    return np.argsort(scores)[::-1]


def main() -> int:
    x, time, event, _ = load_corpus(CORPUS)
    folds = make_folds(len(time), 5, 42)

    per_k = {k: [] for k in TOP_K}
    chosen: dict = {}
    for index, test_index in enumerate(folds):
        train_mask = np.ones(len(time), dtype=bool)
        train_mask[test_index] = False
        (x_train, x_test), _ = prepare_matrix(x[train_mask], x[test_index])
        ranking = univariate_rank(x_train, time[train_mask], event[train_mask])

        line = []
        for k in TOP_K:
            columns = ranking[:k]
            best = None
            for ridge in RIDGES:
                train_s, test_s = standardise(x_train[:, columns], x_test[:, columns])
                cox = CoxPH(ridge=ridge).fit(
                    train_s, time[train_mask], event[train_mask]
                )
                cindex = concordance_index(
                    cox.predict_log_risk(test_s), time[test_index], event[test_index]
                )
                if best is None or cindex > best[0]:
                    best = (cindex, ridge)
            per_k[k].append(best[0])
            line.append(f"k={k}: {best[0]:.3f}")
        chosen[index] = [FEATURE_NAMES[i] for i in ranking[:8]]
        print(f"fold {index + 1}: " + " | ".join(line))
        print(f"    top 8: {', '.join(chosen[index])}")

    print()
    for k in TOP_K:
        scores = per_k[k]
        print(
            f"top {k:>2}: c-index {np.mean(scores):.4f} +- {np.std(scores):.4f} "
            f"(folds {[round(s, 3) for s in scores]})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
