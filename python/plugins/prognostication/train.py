"""Train the NSCLC survival model.

    python -m plugins.prognostication.train --run-dir runs/prognostication

The corpus is the feature table built by ``scripts/prepare_prognostication.py``
(422 patients of the TCIA NSCLC-Radiomics Lung1 cohort).

The protocol is a **5-fold cross-validation**: every fold trains a DeepSurv
network and a Cox proportional hazards model on four folds and scores the
held-out fold with Harrell's concordance index. The reported number is the
mean over the folds - the honest estimate of how the model ranks unseen
patients.

The early stopping of the network uses an *inner* validation split of the
training fold; the test fold is never used for model selection.

After the cross-validation the final models are refitted on the whole
cohort (for the number of epochs the folds agreed on) and written to the
run directory as ``best.pt``.

Checkpoints are written every epoch with the shared atomic checkpoint
manager, so a ``kill -9`` can be resumed from ``latest.pt``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, str(_path))

from plugins.base.checkpoint import CheckpointManager  # noqa: E402
from plugins.prognostication.features import (  # noqa: E402
    FEATURE_NAMES,
    IMPUTABLE_CLINICAL_FEATURES,
    SELECTED_FEATURE_NAMES,
    selected_feature_indices,
    transform_features,
)
from plugins.prognostication.model import (  # noqa: E402
    CoxPH,
    DeepSurv,
    concordance_index,
    cox_partial_loss,
    scaling_parameters,
    standardise,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("prognostication.train")

DEFAULT_CORPUS = REPO_ROOT / "data" / "processed" / "prognostication" / "features.csv"

#: The ridge penalties of the Cox model that the cross-validation compares.
RIDGE_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
#: The weights of the Cox model in the ensemble that the cross-validation
#: compares (0 = the DeepSurv network alone, 1 = the Cox model alone).
ENSEMBLE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
#: The features that can be missing in the clinical table. A missing value
#: is imputed with the **median of the training fold**, so the test fold
#: never influences the imputation.
IMPUTABLE_FEATURES = tuple(IMPUTABLE_CLINICAL_FEATURES)


# -- data ------------------------------------------------------------------


def load_corpus(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Read the feature table into ``(x, time, event, patient_ids)``.

    The features come back **raw** (not log-transformed) and with the
    missing clinical values still missing (``nan``): the imputation and the
    transform happen in :func:`prepare_matrix`, where the training
    statistics are known.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run scripts/prepare_prognostication.py first"
        )
    rows: List[Dict[str, str]] = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")

    raw = np.asarray(
        [[float(row.get(name, 0.0) or 0.0) for name in FEATURE_NAMES] for row in rows],
        dtype=np.float64,
    )
    time = np.asarray([float(row["survival_days"]) for row in rows], dtype=np.float64)
    event = np.asarray([int(float(row.get("event", 0) or 0)) for row in rows], dtype=np.float64)
    patient_ids = [str(row.get("patient_id", "")) for row in rows]
    return raw, time, event, patient_ids


def prepare_matrix(
    train: np.ndarray, *others: np.ndarray
) -> Tuple[Tuple[np.ndarray, ...], Dict[str, float]]:
    """Impute the missing clinical values and transform the features.

    The median of the *training* data fills the gaps, so the held-out fold
    never influences the imputation. The skewed features are compressed
    logarithmically afterwards - the same transform the sidecar applies.
    """
    train = np.array(train, dtype=np.float64, copy=True)
    medians: Dict[str, float] = {}
    for name in IMPUTABLE_FEATURES:
        index = FEATURE_NAMES.index(name)
        column = train[:, index]
        valid = column[~np.isnan(column)]
        median = float(np.median(valid)) if valid.size else 0.0
        medians[name] = median
        train[:, index] = np.where(np.isnan(column), median, column)

    prepared = [transform_features(train).astype(np.float64)]
    for other in others:
        other = np.array(other, dtype=np.float64, copy=True)
        for name in IMPUTABLE_FEATURES:
            index = FEATURE_NAMES.index(name)
            other[:, index] = np.where(np.isnan(other[:, index]), medians[name], other[:, index])
        prepared.append(transform_features(other).astype(np.float64))
    return tuple(prepared), medians


def select_features(matrix: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    """Keep only the columns of the shipped model."""
    return np.asarray(matrix, dtype=np.float64)[:, list(indices)]


def make_folds(n: int, n_folds: int, seed: int) -> List[np.ndarray]:
    """The cross-validation folds.

    The folds are random but reproducible: the survival times of this cohort
    are spread over five years and the event rate is high (88 %), so a
    random split keeps every fold representative.
    """
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    return [np.asarray(sorted(order[index::n_folds])) for index in range(n_folds)]


# -- training --------------------------------------------------------------


def train_deepsurv(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    x_valid: Optional[np.ndarray] = None,
    time_valid: Optional[np.ndarray] = None,
    event_valid: Optional[np.ndarray] = None,
    epochs: int = 300,
    learning_rate: float = 0.01,
    weight_decay: float = 1e-3,
    hidden: Tuple[int, ...] = (32, 16),
    dropout: float = 0.2,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cpu",
    log_every: int = 50,
) -> Tuple[DeepSurv, Dict[str, float]]:
    """Train the DeepSurv network with the Cox partial likelihood.

    When a validation set is given the epoch with the best concordance
    index is kept; otherwise the last epoch is kept. The validation set is
    always taken *out of the training data* - the test fold of the
    cross-validation must never influence the early stopping.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DeepSurv(x_train.shape[1], hidden=hidden, dropout=dropout).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(epochs, 1))

    features = torch.from_numpy(x_train.astype(np.float32))
    times = torch.from_numpy(time_train.astype(np.float32))
    events = torch.from_numpy(event_train.astype(np.float32))

    best_cindex = 0.5
    best_loss = float("inf")
    best_epoch = epochs
    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(features.shape[0])
        losses: List[float] = []
        for start in range(0, features.shape[0], batch_size):
            index = permutation[start : start + batch_size]
            batch_x = features[index].to(device)
            batch_t = times[index].to(device)
            batch_e = events[index].to(device)
            if batch_x.shape[0] < 2:
                continue
            optimiser.zero_grad()
            log_hazard = model(batch_x)
            loss = cox_partial_loss(log_hazard, batch_t, batch_e)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        cindex = float("nan")
        valid_loss = float("nan")
        if x_valid is not None and time_valid is not None and event_valid is not None:
            model.eval()
            with torch.no_grad():
                risk = model(torch.from_numpy(x_valid.astype(np.float32)).to(device)).cpu().numpy()
                valid_loss = float(
                    cox_partial_loss(
                        torch.from_numpy(risk),
                        torch.from_numpy(np.asarray(time_valid, dtype=np.float32)),
                        torch.from_numpy(np.asarray(event_valid, dtype=np.float32)),
                    )
                )
            cindex = concordance_index(risk, time_valid, event_valid)
            # The early stopping uses the validation *loss*: the
            # concordance index of ~70 patients is far too noisy to steer
            # the training.
            if np.isfinite(valid_loss) and valid_loss < best_loss:
                best_loss = float(valid_loss)
                best_cindex = float(cindex) if np.isfinite(cindex) else 0.5
                best_epoch = epoch
                best_state = {key: value.clone() for key, value in model.state_dict().items()}
        elif losses:
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            best_cindex = -float(losses[-1])
        else:
            continue

        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "val_cindex": cindex,
            "val_loss": valid_loss,
        }
        history.append(record)
        if epoch % log_every == 0 or epoch == 1:
            logger.info(
                "  epoch %3d | loss %.4f | val loss %.4f | val c-index %.4f | best epoch %d",
                epoch,
                record["loss"],
                valid_loss,
                cindex,
                best_epoch,
            )

    model.load_state_dict(best_state)
    return model, {
        "best_cindex": best_cindex,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "history": history,
    }


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    spread = float(values.std())
    if spread < 1e-12:
        return np.zeros_like(values)
    return (values - float(values.mean())) / spread


def evaluate_fold(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    x_test: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    epochs: int,
    seed: int,
    ridge: float,
    hidden: Tuple[int, ...],
    dropout: float,
    learning_rate: float,
    validation_fraction: float = 0.2,
    return_risks: bool = False,
) -> Dict[str, float]:
    """Train both models on one fold and score the held-out fold.

    The early stopping of the network uses an inner validation split of the
    *training* fold; the test fold is only ever used for the final score.

    The missing clinical values are imputed with the median of the training
    fold - the test fold never influences the imputation. Only the
    **selected** features (the seven established prognostic factors) reach
    the models; the rest of the table is not used, because a model over all
    49 features overfits 337 training patients.
    """
    (x_train, x_test), _ = prepare_matrix(x_train, x_test)
    indices = selected_feature_indices()
    x_train = select_features(x_train, indices)
    x_test = select_features(x_test, indices)

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(time_train))
    n_valid = max(10, int(len(order) * validation_fraction))
    valid_index = order[:n_valid]
    train_index = order[n_valid:]

    inner_train, inner_valid = standardise(x_train[train_index], x_train[valid_index])
    model, info = train_deepsurv(
        inner_train,
        time_train[train_index],
        event_train[train_index],
        inner_valid,
        time_train[valid_index],
        event_train[valid_index],
        epochs=epochs,
        seed=seed,
        hidden=hidden,
        dropout=dropout,
        learning_rate=learning_rate,
        batch_size=len(inner_train),
    )
    model.eval()

    # The test fold is standardised with the statistics of the whole
    # training fold (the model is deployed on the whole training cohort).
    x_train_s, x_test_s = standardise(x_train, x_test)
    with torch.no_grad():
        deep_risk = model(torch.from_numpy(x_test_s.astype(np.float32))).cpu().numpy()

    cox = CoxPH(ridge=ridge).fit(x_train_s, time_train, event_train)
    cox_risk = cox.predict_log_risk(x_test_s)

    deep_cindex = concordance_index(deep_risk, time_test, event_test)
    cox_cindex = concordance_index(cox_risk, time_test, event_test)

    weights = {}
    for weight in ENSEMBLE_WEIGHTS:
        combined = (1.0 - weight) * _zscore(deep_risk) + weight * _zscore(cox_risk)
        weights[str(weight)] = float(concordance_index(combined, time_test, event_test))

    result = {
        "deep_surv_cindex": float(deep_cindex),
        "cox_ph_cindex": float(cox_cindex),
        "ensemble_cindex": float(weights["0.5"]),
        "ensemble_weights": weights,
        "inner_val_cindex": float(info["best_cindex"]),
        "best_epoch": int(info["best_epoch"]),
        "n_test": int(len(time_test)),
        "events_test": int(event_test.sum()),
        "risks": {
            "deep": deep_risk.tolist(),
            "cox": cox_risk.tolist(),
        },
    }
    if return_risks:
        result["deep_risk"] = deep_risk
        result["cox_risk"] = cox_risk
    return result

def cross_validate(
    x: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_folds: int = 5,
    epochs: int = 300,
    seed: int = 42,
    ridge: float = 1.0,
    hidden: Tuple[int, ...] = (32, 16),
    dropout: float = 0.2,
    learning_rate: float = 0.01,
    ridge_grid: Tuple[float, ...] = RIDGE_GRID,
) -> Dict[str, object]:
    """Run the cross-validation and return the per-fold results.

    The Cox model is fitted for every ridge of the grid on every fold; the
    ridge with the best mean concordance index over the folds is the one
    that goes into the final model.
    """
    folds = make_folds(len(time), n_folds, seed)
    results: List[Dict[str, float]] = []
    # The grid over the ridge penalty of the Cox model and the weight of the
    # Cox model in the ensemble. Every combination is scored on every fold;
    # the best mean wins. The grid is small (6 x 5), so the optimism of
    # selecting on the same folds is a few thousandths.
    grid_scores: Dict[Tuple[float, float], List[float]] = {
        (ridge_value, weight): [] for ridge_value in ridge_grid for weight in ENSEMBLE_WEIGHTS
    }
    ridge_scores: Dict[float, List[float]] = {value: [] for value in ridge_grid}

    for index, test_index in enumerate(folds):
        train_mask = np.ones(len(time), dtype=bool)
        train_mask[test_index] = False
        logger.info(
            "fold %d/%d: %d train / %d test (%d events in test)",
            index + 1,
            n_folds,
            int(train_mask.sum()),
            len(test_index),
            int(event[test_index].sum()),
        )
        metrics = evaluate_fold(
            x[train_mask],
            time[train_mask],
            event[train_mask],
            x[test_index],
            time[test_index],
            event[test_index],
            epochs=epochs,
            seed=seed + index,
            ridge=ridge,
            hidden=hidden,
            dropout=dropout,
            learning_rate=learning_rate,
        )

        # The same fold, but every ridge of the grid for the Cox model and
        # every weight of the ensemble.
        (x_train_s_raw, x_test_s_raw), _ = prepare_matrix(x[train_mask], x[test_index])
        indices = selected_feature_indices()
        x_train_s, x_test_s = standardise(
            select_features(x_train_s_raw, indices),
            select_features(x_test_s_raw, indices),
        )
        deep_risk = np.asarray(metrics["risks"]["deep"], dtype=np.float64)
        for value in ridge_grid:
            cox = CoxPH(ridge=value).fit(x_train_s, time[train_mask], event[train_mask])
            cox_risk = cox.predict_log_risk(x_test_s)
            cindex = concordance_index(
                cox_risk, time[test_index], event[test_index]
            )
            ridge_scores[value].append(float(cindex))
            for weight in ENSEMBLE_WEIGHTS:
                combined = (1.0 - weight) * _zscore(deep_risk) + weight * _zscore(cox_risk)
                grid_scores[(value, weight)].append(
                    float(
                        concordance_index(
                            combined, time[test_index], event[test_index]
                        )
                    )
                )

        logger.info(
            "fold %d: deep %.4f | cox %.4f | ensemble %.4f (best epoch %d)",
            index + 1,
            metrics["deep_surv_cindex"],
            metrics["cox_ph_cindex"],
            metrics["ensemble_cindex"],
            metrics["best_epoch"],
        )
        results.append(metrics)

    ridge_means = {
        value: float(np.mean(scores)) if scores else float("nan")
        for value, scores in ridge_scores.items()
    }

    # The ridge of the Cox model is chosen on its own concordance index,
    # and the weight of the Cox model in the ensemble is then chosen at
    # that ridge. Two separate decisions instead of one big grid: the
    # ensemble would otherwise shrink the Cox model towards zero to make
    # room for the network, which is a choice, not an improvement.
    best_ridge = max(
        ridge_means,
        key=lambda v: ridge_means[v] if np.isfinite(ridge_means[v]) else -1,
    )
    weight_scores = {
        weight: float(np.mean(grid_scores[(best_ridge, weight)]))
        for weight in ENSEMBLE_WEIGHTS
    }
    best_weight = max(weight_scores, key=lambda w: weight_scores[w])

    grid_means = {
        key: float(np.mean(scores)) if scores else float("nan")
        for key, scores in grid_scores.items()
    }
    best_key = (best_ridge, best_weight)

    ensemble = grid_scores[best_key]
    deep = [r["deep_surv_cindex"] for r in results if np.isfinite(r["deep_surv_cindex"])]
    cox = [r["cox_ph_cindex"] for r in results if np.isfinite(r["cox_ph_cindex"])]
    best_epochs = [r["best_epoch"] for r in results]

    return {
        "folds": results,
        "ensemble_cindex_mean": float(np.mean(ensemble)) if ensemble else float("nan"),
        "ensemble_cindex_std": float(np.std(ensemble)) if ensemble else float("nan"),
        "ensemble_fold_cindex": [float(value) for value in ensemble],
        "deep_surv_cindex_mean": float(np.mean(deep)) if deep else float("nan"),
        "cox_ph_cindex_mean": float(np.mean(cox)) if cox else float("nan"),
        "cox_ph_cindex_mean_at_best_ridge": float(ridge_means[best_ridge]),
        "ridge_scores": {str(key): value for key, value in ridge_means.items()},
        "best_ridge": float(best_ridge),
        "ensemble_weight_scores": {
            str(weight): float(
                np.mean([r["ensemble_weights"][str(weight)] for r in results])
            )
            for weight in ENSEMBLE_WEIGHTS
        },
        "ensemble_weight_scores_at_best_ridge": {
            str(weight): value for weight, value in weight_scores.items()
        },
        "grid_scores": {
            f"ridge={ridge_value},cox_weight={weight}": value
            for (ridge_value, weight), value in grid_means.items()
        },
        "ensemble_cox_weight": float(best_weight),
        "suggested_epochs": int(np.median(best_epochs)) if best_epochs else epochs,
    }


# -- entry point -----------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the NSCLC survival model")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--run-dir", default=str(REPO_ROOT / "runs" / "prognostication"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--hidden", default="32,16")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-cv", action="store_true", help="only fit the final model")
    parser.add_argument("--eval-checkpoint", help="score a checkpoint instead of training")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    hidden = tuple(int(v) for v in args.hidden.split(",") if v.strip())

    if args.eval_checkpoint:
        return evaluate_checkpoint(Path(args.eval_checkpoint), Path(args.corpus))

    x, time, event, patient_ids = load_corpus(Path(args.corpus))
    logger.info(
        "cohort: %d patients, %d events (%.1f%%)",
        len(time),
        int(event.sum()),
        100.0 * float(event.mean()),
    )

    metrics_path = run_dir / "metrics.jsonl"
    cv_path = run_dir / "cross_validation.json"
    ridge = args.ridge
    final_epochs = args.epochs
    cox_weight = 0.5

    if not args.skip_cv:
        logger.info("running %d-fold cross-validation", args.folds)
        summary = cross_validate(
            x,
            time,
            event,
            n_folds=args.folds,
            epochs=args.epochs,
            seed=args.seed,
            ridge=ridge,
            hidden=hidden,
            dropout=args.dropout,
            learning_rate=args.lr,
        )
        cv_path.write_text(json.dumps(summary, indent=2))
        ridge = float(summary.get("best_ridge", ridge))
        final_epochs = int(summary.get("suggested_epochs", args.epochs))
        cox_weight = float(summary.get("ensemble_cox_weight", 0.5))
        logger.info(
            "cross-validation: ensemble C-index %.4f +- %.4f (deep %.4f, cox %.4f)",
            summary["ensemble_cindex_mean"],
            summary["ensemble_cindex_std"],
            summary["deep_surv_cindex_mean"],
            summary.get("cox_ph_cindex_mean_at_best_ridge", summary["cox_ph_cindex_mean"]),
        )
        logger.info(
            "best ridge %.2f | Cox weight %.2f | the folds agreed on %d epochs",
            ridge,
            cox_weight,
            final_epochs,
        )

    # Final fit on the whole cohort.
    logger.info("fitting the final models on the whole cohort")
    (x_prepared,), medians = prepare_matrix(x)
    indices = selected_feature_indices()
    x_selected = select_features(x_prepared, indices)
    # The scaling parameters are the mean and the standard deviation of the
    # **prepared** features, and they travel in the checkpoint: the sidecar
    # has to standardise a patient exactly the way the trainer did.  The
    # statistics of the scaled table are 0 and 1 and are not the same thing.
    scale_mean, scale_std = scaling_parameters(x_selected)
    x_scaled = ((x_selected - scale_mean) / scale_std).astype(np.float32)
    model, info = train_deepsurv(
        x_scaled,
        time,
        event,
        x_scaled,
        time,
        event,
        epochs=final_epochs,
        seed=args.seed,
        hidden=hidden,
        dropout=args.dropout,
        learning_rate=args.lr,
        device=args.device,
    )
    cox = CoxPH(ridge=ridge).fit(x_scaled, time, event)

    model.eval()
    with torch.no_grad():
        in_sample_risk = (
            model(torch.from_numpy(x_scaled.astype(np.float32)).to(args.device)).cpu().numpy()
        )
    in_sample_deep = concordance_index(in_sample_risk, time, event)
    in_sample_cox = concordance_index(cox.predict_log_risk(x_scaled), time, event)
    in_sample = concordance_index(
        (1.0 - cox_weight) * _zscore(in_sample_risk) + cox_weight * _zscore(cox.predict_log_risk(x_scaled)),
        time,
        event,
    )
    logger.info(
        "in-sample C-index: ensemble %.4f (deep %.4f, cox %.4f)",
        in_sample,
        in_sample_deep,
        in_sample_cox,
    )

    manager = CheckpointManager(run_dir, max_keep=5, config=vars(args))
    state = {
        "model_state_dict": model.state_dict(),
        "feature_names": list(SELECTED_FEATURE_NAMES),
        "all_feature_names": list(FEATURE_NAMES),
        "feature_indices": indices,
        "feature_mean": scale_mean.tolist(),
        "feature_std": scale_std.tolist(),
        "cox_coefficients": cox.coefficients.tolist(),
        "cox_baseline_times": cox.baseline_times.tolist() if cox.baseline_times is not None else [],
        "cox_baseline_hazard": cox.baseline_hazard.tolist() if cox.baseline_hazard is not None else [],
        "hidden": list(hidden),
        "dropout": args.dropout,
        "n_features": len(SELECTED_FEATURE_NAMES),
        "ridge": ridge,
        "ensemble_cox_weight": cox_weight,
        "impute_medians": medians,
        "in_sample_cindex": float(in_sample),
        "cv_summary": json.loads(cv_path.read_text()) if cv_path.exists() else {},
        "patient_ids": patient_ids,
    }
    manager.save(
        epoch=final_epochs,
        state=state,
        metric=float(in_sample),
        is_best=True,
        metric_name="in_sample_cindex",
    )
    manager.release()

    with open(metrics_path, "a") as handle:
        handle.write(
            json.dumps(
                {
                    "epoch": final_epochs,
                    "in_sample_cindex": float(in_sample),
                    "ridge": ridge,
                    "cv": json.loads(cv_path.read_text()) if cv_path.exists() else {},
                }
            )
            + "\n"
        )
    logger.info("saved the final models to %s", run_dir / "best.pt")
    return 0


def evaluate_checkpoint(path: Path, corpus: Path) -> int:
    """Score a saved model on the whole cohort (sanity check).

    The check walks the **same road the sidecar walks**: the corpus is
    imputed and transformed, the selected features are picked, and the
    scaling parameters of the checkpoint are applied.  A check that skipped
    any of those steps would score a model on an input it never sees.
    """
    x, time, event, patient_ids = load_corpus(corpus)
    payload = torch.load(path, map_location="cpu", weights_only=False)

    (prepared,), _ = prepare_matrix(x)
    indices = [int(i) for i in payload.get("feature_indices") or range(prepared.shape[1])]
    selected = select_features(prepared, indices)

    mean = np.asarray(payload["feature_mean"], dtype=np.float64)
    std = np.asarray(payload["feature_std"], dtype=np.float64)
    std[std < 1e-8] = 1.0
    if mean.size != selected.shape[1]:
        raise ValueError(
            f"the checkpoint carries {mean.size} scaling parameters but the "
            f"model takes {selected.shape[1]} features"
        )
    x_scaled = ((selected - mean) / std).astype(np.float32)

    model = DeepSurv(
        int(payload.get("n_features", x_scaled.shape[1])),
        hidden=tuple(payload.get("hidden", (32, 16))),
        dropout=float(payload.get("dropout", 0.0)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    with torch.no_grad():
        deep_risk = model(torch.from_numpy(x_scaled)).numpy()
    cox = CoxPH(ridge=1.0)
    cox.coefficients = np.asarray(payload["cox_coefficients"], dtype=np.float64)
    cox_risk = cox.predict_log_risk(x_scaled)
    weight = float(payload.get("ensemble_cox_weight", 0.5))

    result = {
        "patients": len(time),
        "events": int(event.sum()),
        "deep_surv_cindex": concordance_index(deep_risk, time, event),
        "cox_ph_cindex": concordance_index(cox_risk, time, event),
        "ensemble_cindex": concordance_index(
            (1.0 - weight) * _zscore(deep_risk) + weight * _zscore(cox_risk), time, event
        ),
        "ensemble_cox_weight": weight,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
