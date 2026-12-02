"""Behavioural distance between games (Current-fullH).

For each solver, the exploitability gap and movement responses of all its
configuration x initialisation runs are pooled and sorted at every time step.
Two games are compared by the mean absolute difference of these sorted,
TRAIN-scaled responses, i.e. the one-dimensional Wasserstein-1 distance at
each time, averaged over times, the two signals and the solvers.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy.spatial.distance import cdist

SIGNALS = ("gap", "motion")


def robust_scale(values: np.ndarray) -> float:
    """Return a positive spread: IQR, then q90 - q10, then standard deviation."""
    values = np.asarray(values)
    q10, q25, q75, q90 = np.quantile(values, [0.1, 0.25, 0.75, 0.9])
    for scale in (q75 - q25, q90 - q10, np.std(values)):
        if scale > 1e-7:
            return float(scale)
    return 1.0


def sorted_responses(per_condition: Sequence[np.ndarray]) -> np.ndarray:
    """Pool one solver's runs and sort them independently at every time step.

    Args:
        per_condition: One float32 array per configuration of the solver, each
            of shape ``(games, K, time)``.

    Returns:
        float32 array of shape ``(games, configurations * K, time)``.
    """
    return np.sort(np.concatenate(list(per_condition), axis=1), axis=1)


def solver_distance(query: Dict[str, np.ndarray], reference: Dict[str, np.ndarray],
                    scale: Dict[str, float]) -> np.ndarray:
    """Distance contributed by one solver (float64).

    Args:
        query: ``{"gap": ..., "motion": ...}`` sorted responses of the query
            games, as returned by :func:`sorted_responses`.
        reference: The same for the reference games.
        scale: TRAIN scale of each signal for this solver.

    Returns:
        Array of shape ``(query games, reference games)``: the mean over both
        signals of the time-averaged empirical W1 distance.
    """
    first = next(iter(query.values()))
    distance = np.zeros((len(first), len(next(iter(reference.values())))))
    for signal in SIGNALS:
        q = query[signal].reshape(len(query[signal]), -1) / scale[signal]
        r = reference[signal].reshape(len(reference[signal]), -1) / scale[signal]
        distance += cdist(q, r, "cityblock") / q.shape[1] / 2
    return distance


def mean_of_solvers(per_solver: Iterable[np.ndarray]) -> np.ndarray:
    """Equal-weight average of per-solver distances (sum, then divide).

    Used for the TRAIN panel distances that define the landmark MDS and for
    the structural-family and controlled-path games.
    """
    return np.mean(np.stack(list(per_solver)), axis=0)


def accumulated_mean(per_solver: Iterable[np.ndarray], count: int) -> np.ndarray:
    """Equal-weight average accumulated as ``sum_s d_s / count`` (float64).

    Used when mapping the 20k recogniser games of the full atlas.  The
    summation order is kept so that stored distances are bitwise reproducible.
    """
    total = None
    for value in per_solver:
        term = value / count
        total = term if total is None else total + term
    return total


def fit_signal_scales(train_responses: Dict[str, Dict[str, List[np.ndarray]]]) -> Dict[str, Dict[str, float]]:
    """Fit one robust scale per solver and signal from TRAIN responses.

    Args:
        train_responses: ``{solver: {"gap": [...], "motion": [...]}}`` with one
            float32 array per configuration, holding every run and time step of
            the TRAIN panel games.

    Returns:
        ``{solver: {"gap": scale, "motion": scale}}``.
    """
    scales: Dict[str, Dict[str, float]] = {}
    for solver, signals in train_responses.items():
        scales[solver] = {
            signal: robust_scale(np.concatenate([np.asarray(part).reshape(-1)
                                                 for part in signals[signal]]))
            for signal in SIGNALS
        }
    return scales
