"""Hyper-parameter sweep for the DeepSurv half of the survival ensemble.

    python scripts/sweep_prognostication.py

Every configuration is scored with the same 5-fold protocol as
``plugins/prognostication/train.py``: the early stopping uses an inner
validation split of the training fold, the test fold is only used for the
final score. The result is written to ``runs/prognostication/sweep.json``.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = REPO_ROOT / "python"
for _p in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from plugins.prognostication.model import CoxPH, concordance_index, standardise
from plugins.prognostication.train import (
    _zscore,
    load_corpus,
    make_folds,
    train_deepsurv,
)

CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"


def main() -> int:
    x, time, event, _ = load_corpus(CORPUS)
    folds = make_folds(len(time), 5, 42)

    grid = {
        "batch_size": [64, 337],
        "learning_rate": [0.005, 0.02, 0.05],
        "dropout": [0.2, 0.5],
        "weight_decay": [1e-3, 1e-2],
    }
    keys = list(grid)
    results = []
    for values in itertools.product(*(grid[key] for key in keys)):
        config = dict(zip(keys, values))
        scores = []
        for index, test_index in enumerate(folds):
            train_mask = np.ones(len(time), dtype=bool)
            train_mask[test_index] = False
            rng = np.random.RandomState(42 + index)
            order = rng.permutation(int(train_mask.sum()))
            n_valid = max(10, int(len(order) * 0.2))
            valid_index = order[:n_valid]
            train_index = order[n_valid:]

            inner_train, inner_valid = standardise(
                x[train_mask][train_index], x[train_mask][valid_index]
            )
            model, _ = train_deepsurv(
                inner_train,
                time[train_mask][train_index],
                event[train_mask][train_index],
                inner_valid,
                time[train_mask][valid_index],
                event[train_mask][valid_index],
                epochs=300,
                seed=42 + index,
                hidden=(32, 16),
                dropout=config["dropout"],
                learning_rate=config["learning_rate"],
                weight_decay=config["weight_decay"],
                batch_size=config["batch_size"],
                log_every=1000,
            )
            model.eval()
            _, x_test = standardise(x[train_mask], x[test_index])
            with __import__("torch").no_grad():
                risk = model(
                    __import__("torch").from_numpy(x_test.astype(np.float32))
                ).numpy()
            scores.append(concordance_index(risk, time[test_index], event[test_index]))
        mean = float(np.mean(scores))
        results.append({"config": config, "mean_cindex": mean, "folds": scores})
        print(
            f"{config} -> c-index {mean:.4f} ({', '.join(f'{s:.3f}' for s in scores)})",
            flush=True,
        )

    results.sort(key=lambda item: item["mean_cindex"], reverse=True)
    out = REPO_ROOT / "runs" / "prognostication" / "sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nbest: {results[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
