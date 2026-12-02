"""The survival models: a DeepSurv network and a Cox proportional hazards model.

Both consume the same feature vector (radiomics + clinical) and both are
trained with the Cox partial likelihood, so their risk scores can simply be
averaged.

The network is deliberately tiny (well under 5M parameters, in fact under
10k): with 422 patients and 22 features a large model would only overfit.
The Cox model is a plain linear model fitted with Newton-Raphson - no extra
dependency (``lifelines``/``scikit-survival`` are not installed and the
project keeps its dependency list small).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

__all__ = [
    "DeepSurv",
    "CoxPH",
    "cox_partial_loss",
    "concordance_index",
    "fit_cox_ph",
    "scaling_parameters",
    "standardise",
]


class DeepSurv(nn.Module):
    """A small feed-forward hazard-ratio network.

    The output is the log hazard ratio; the baseline hazard is left implicit
    (the ranking is what matters for the concordance index).
    """

    def __init__(
        self,
        n_features: int,
        hidden: Sequence[int] = (32, 16),
        dropout: float = 0.2,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        previous = n_features
        for width in hidden:
            layers.append(nn.Linear(previous, width))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(width))
            layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)
        self.n_features = n_features

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """The log hazard ratio of every row of ``features``."""
        return self.network(features).squeeze(-1)


def cox_partial_loss(
    log_hazard: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """The (negated) Breslow partial log likelihood of the Cox model.

    ``log_hazard`` are the log hazard ratios of the batch, ``time`` the
    follow-up times and ``event`` the censoring indicators (1 = event).

    The risk set of a patient is everybody who is still under observation at
    that moment, i.e. everybody with a follow-up time that is **not shorter**.
    For tied times the risk set of the whole tie group is used (Breslow).
    """
    order = torch.argsort(time)
    time = time[order]
    event = event[order]
    log_hazard = log_hazard[order]

    event_mask = event > 0.5
    if event_mask.sum() == 0:
        return torch.tensor(0.0, device=time.device, requires_grad=True)

    risk = torch.exp(log_hazard)
    # Suffix sums: ``suffix[i]`` is the total risk of everybody from i on.
    suffix = torch.flip(torch.cumsum(torch.flip(risk, [0]), 0), [0])

    # The risk set of a tie group is the suffix sum at its first member.
    first_of_group = torch.ones_like(time, dtype=torch.bool)
    first_of_group[1:] = time[1:] != time[:-1]
    group_starts = torch.nonzero(first_of_group, as_tuple=False).flatten()
    group_risk = suffix[group_starts]
    risk_set = group_risk[torch.cumsum(first_of_group.long(), 0) - 1]

    log_risk_set = torch.log(risk_set[event_mask] + eps)
    numerator = log_hazard[event_mask].sum()
    denominator = log_risk_set.sum()
    return -(numerator - denominator)


def concordance_index(
    risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
) -> float:
    """Harrell's concordance index.

    A pair of patients is *comparable* when the order of their deaths is
    known: either the patient with the shorter follow-up had an event, or
    the patient with the longer follow-up had an event while the other one
    was still alive. The pair is concordant when the patient who died first
    had the higher risk score.
    """
    risk = np.asarray(risk, dtype=np.float64).ravel()
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event).ravel().astype(bool)

    if risk.size < 2:
        return float("nan")

    # The pairs are compared in the order of the follow-up time; the input
    # does not have to be sorted.
    order = np.argsort(time, kind="mergesort")
    risk = risk[order]
    time = time[order]
    event = event[order]

    concordant = 0.0
    permissible = 0.0
    for i in range(len(time)):
        for j in range(i + 1, len(time)):
            if time[i] == time[j]:
                # Tied follow-up: comparable only when exactly one of them
                # had the event; the event holder should carry the risk.
                if event[i] == event[j]:
                    continue
                permissible += 1.0
                if risk[i] == risk[j]:
                    concordant += 0.5
                elif (event[i] and risk[i] > risk[j]) or (event[j] and risk[j] > risk[i]):
                    concordant += 1.0
                continue
            if event[i]:
                # The patient that died earlier should have the higher risk.
                permissible += 1.0
                if risk[i] > risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
            elif event[j]:
                # The patient that survived longer should have the lower risk.
                permissible += 1.0
                if risk[i] < risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
    if permissible == 0:
        return float("nan")
    return float(concordant / permissible)


class CoxPH:
    """Cox proportional hazards by Newton-Raphson.

    The partial likelihood is maximised with a Levenberg-style damping step,
    which is enough for the small, well-conditioned feature sets of this
    project.
    """

    def __init__(self, ridge: float = 1.0, max_iter: int = 50, tol: float = 1e-7):
        self.ridge = ridge
        self.max_iter = max_iter
        self.tol = tol
        self.coefficients: Optional[np.ndarray] = None
        self.baseline_hazard: Optional[np.ndarray] = None
        self.baseline_times: Optional[np.ndarray] = None
        self.log_likelihood: float = float("nan")

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _log_partial_likelihood(
        beta: np.ndarray, x: np.ndarray, time: np.ndarray, event: np.ndarray
    ) -> float:
        """The Breslow partial log likelihood."""
        eta = x @ beta
        order = np.argsort(time)
        time_sorted = time[order]
        event_sorted = event[order]
        eta_sorted = eta[order]
        risk = np.exp(np.clip(eta_sorted, -50, 50))

        # The risk set of a tie group is the suffix sum at its first member.
        suffix = np.cumsum(risk[::-1])[::-1]
        first_of_group = np.ones(len(time_sorted), dtype=bool)
        first_of_group[1:] = time_sorted[1:] != time_sorted[:-1]
        group_starts = np.nonzero(first_of_group)[0]
        group_index = np.cumsum(first_of_group) - 1
        risk_set = suffix[group_starts][group_index]

        mask = event_sorted > 0.5
        if not mask.any():
            return float("-inf")
        return float(eta_sorted[mask].sum() - np.log(risk_set[mask]).sum())

    # -- fitting -----------------------------------------------------------

    def fit(self, x: np.ndarray, time: np.ndarray, event: np.ndarray) -> "CoxPH":
        x = np.asarray(x, dtype=np.float64)
        time = np.asarray(time, dtype=np.float64).ravel()
        event = np.asarray(event).ravel().astype(np.float64)
        n_features = x.shape[1]

        beta = np.zeros(n_features, dtype=np.float64)
        damping = 1e-4
        previous = self._log_partial_likelihood(beta, x, time, event)

        order = np.argsort(time)
        time_sorted = time[order]
        event_sorted = event[order]
        x_sorted = x[order]

        # The tie groups of the sorted data.
        first_of_group = np.ones(len(time_sorted), dtype=bool)
        first_of_group[1:] = time_sorted[1:] != time_sorted[:-1]
        group_starts = np.nonzero(first_of_group)[0]
        group_ends = np.append(group_starts[1:], len(time_sorted))

        for _ in range(self.max_iter):
            eta = x_sorted @ beta
            risk = np.exp(np.clip(eta, -50, 50))

            gradient = np.zeros(n_features, dtype=np.float64)
            hessian = np.zeros((n_features, n_features), dtype=np.float64)

            # Walk the tie groups from the longest follow-up to the shortest
            # and accumulate the risk set on the way.
            s0 = 0.0
            s1 = np.zeros(n_features, dtype=np.float64)
            s2 = np.zeros((n_features, n_features), dtype=np.float64)
            for group in range(len(group_starts) - 1, -1, -1):
                start = int(group_starts[group])
                end = int(group_ends[group])
                weights = risk[start:end]
                block = x_sorted[start:end]
                s0 += float(weights.sum())
                s1 += (weights[:, None] * block).sum(axis=0)
                s2 += np.einsum("i,ij,ik->jk", weights, block, block)

                deaths = event_sorted[start:end]
                n_deaths = float(deaths.sum())
                if n_deaths <= 0 or s0 <= 0:
                    continue
                mean = s1 / s0
                # Only the patients with an event contribute their own x.
                gradient += block[deaths > 0.5].sum(axis=0) - n_deaths * mean
                hessian += n_deaths * (-s2 / s0 + np.outer(mean, mean))

            gradient -= self.ridge * beta
            hessian -= self.ridge * np.eye(n_features)
            hessian = hessian - damping * np.eye(n_features)

            try:
                # Newton step for the *maximum* of the partial likelihood:
                # the Hessian of the log likelihood is negative definite, so
                # the update is beta - H^-1 * gradient.
                step = np.linalg.solve(hessian, -gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hessian, -gradient, rcond=None)[0]
            new_beta = beta + step

            current = self._log_partial_likelihood(new_beta, x, time, event)
            if not np.isfinite(current):
                damping *= 10.0
                if damping > 1e8:
                    break
                continue
            if current < previous:
                damping = max(damping * 10.0, 1e-8)
                if damping > 1e8:
                    break
                continue

            beta = new_beta
            improvement = current - previous
            previous = current
            damping = max(damping / 10.0, 1e-8)
            if np.max(np.abs(step)) < self.tol or abs(improvement) < self.tol:
                break

        self.coefficients = beta
        self.log_likelihood = previous
        self._fit_baseline(x, time, event)
        return self

    def _fit_baseline(self, x: np.ndarray, time: np.ndarray, event: np.ndarray) -> None:
        """The Breslow baseline hazard (used for the survival curve)."""
        beta = self.coefficients
        eta = x @ beta
        order = np.argsort(time)
        time_sorted = time[order]
        event_sorted = event[order]
        eta_sorted = eta[order]

        unique_times = np.unique(time_sorted)
        baseline_times: List[float] = []
        baseline_hazard: List[float] = []
        risk = np.exp(np.clip(eta_sorted, -50, 50))
        for value in unique_times:
            mask = time_sorted == value
            deaths = float(event_sorted[mask].sum())
            at_risk = float((time_sorted >= value).sum())
            if deaths <= 0 or at_risk <= 0:
                continue
            # Breslow: d / sum of the risk set.
            risk_set = float(risk[time_sorted >= value].sum())
            baseline_times.append(float(value))
            baseline_hazard.append(deaths / max(risk_set, 1e-12))
        self.baseline_times = np.asarray(baseline_times, dtype=np.float64)
        self.baseline_hazard = np.asarray(baseline_hazard, dtype=np.float64)

    # -- prediction --------------------------------------------------------

    def predict_log_risk(self, x: np.ndarray) -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("the Cox model has not been fitted")
        return np.asarray(x, dtype=np.float64) @ self.coefficients

    def survival(self, x: np.ndarray, times: Sequence[float]) -> np.ndarray:
        """The survival probability of every row at every time point."""
        if self.coefficients is None or self.baseline_times is None:
            raise RuntimeError("the Cox model has not been fitted")
        log_risk = self.predict_log_risk(x)
        times = np.asarray(times, dtype=np.float64)
        out = np.zeros((len(log_risk), len(times)), dtype=np.float64)
        for index, moment in enumerate(times):
            mask = self.baseline_times <= moment
            cumulative = float(self.baseline_hazard[mask].sum()) if mask.any() else 0.0
            out[:, index] = np.exp(-cumulative * np.exp(log_risk))
        return out

    def to_dict(self) -> Dict[str, object]:
        return {
            "coefficients": self.coefficients.tolist() if self.coefficients is not None else [],
            "ridge": self.ridge,
            "log_likelihood": self.log_likelihood,
        }


def scaling_parameters(train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The mean and the standard deviation that z-score a feature table.

    The two numbers are the **scaling parameters** of the model: the sidecar
    has to subtract the same mean and divide by the same standard deviation
    as the trainer did, so they travel in the model metadata.  The statistics
    of the *already scaled* table are 0 and 1 and are not the same thing.
    """
    mean = np.asarray(train, dtype=np.float64).mean(axis=0)
    std = np.asarray(train, dtype=np.float64).std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def standardise(
    train: np.ndarray, *others: np.ndarray
) -> Tuple[np.ndarray, ...]:
    """Z-score the features using the training statistics."""
    mean, std = scaling_parameters(train)

    def apply(values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values, dtype=np.float64) - mean) / std).astype(np.float32)

    return (apply(train),) + tuple(apply(other) for other in others)
