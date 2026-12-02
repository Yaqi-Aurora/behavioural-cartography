"""Frozen-representation readouts and the metrics reported in the paper."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEEN =("auc200", "last20_gap", "late_motion")
WITHHELD = ("late_recurrence", "late_reversal")
TARGETS = SEEN + WITHHELD


def knn_median(distance: np.ndarray, reference_targets: np.ndarray, k: int = 10,
               stable: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Median of the targets of the ``k`` nearest labelled games.

    Args:
        distance: Query-to-labelled distances, shape ``(queries, labelled)``.
        reference_targets: Targets of the labelled games, ``(labelled, ...)``.
        k: Number of neighbours.
        stable: Break distance ties by reference order (stable sort) instead
            of using ``np.argpartition``.

    Returns:
        Predictions and neighbour positions (columns of ``distance``).
    """
    if stable:
        neighbours = np.argsort(distance, axis=1, kind="stable")[:, :k]
    else:
        neighbours = np.argpartition(distance, k - 1, axis=1)[:, :k]
    return np.median(reference_targets[neighbours], axis=1), neighbours


def nmae_rows(prediction: np.ndarray, truth: np.ndarray, label_targets: np.ndarray,
              pool_targets: np.ndarray, names: Sequence[str], families: Sequence[str],
              **keys) -> List[dict]:
    """Score predictions against the constant median of the labelled targets.

    NMAE = MAE(prediction) / MAE(median of labelled targets); 1 is the constant
    reference and lower is better.  A target enters macro averages only if it
    varies over the TRAIN+DEV panel and its denominator exceeds 1e-12.
    """
    baseline = np.abs(np.median(label_targets, axis=0) - truth).mean(axis=0)
    mae = np.abs(prediction - truth).mean(axis=0)
    valid = (np.ptp(pool_targets, axis=0) > 1e-12) & (baseline > 1e-12)
    return [dict(**keys, target=name, family=family, mae=float(mae[j]),
                 constant_median_mae=float(baseline[j]),
                 nmae=float(mae[j] / baseline[j]) if valid[j] else np.nan,
                 valid_macro=bool(valid[j]))
            for j, (name, family) in enumerate(zip(names, families))]


def full_library_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Full-library macro NMAE: mean over valid targets per seed, then over seeds."""
    data = rows[rows.valid_macro]
    per_seed = data.groupby(["method", "family", "seed", "budget"]).nmae.mean().reset_index()
    return per_seed.groupby(["method", "family", "budget"]).nmae.agg(
        mean="mean", std="std").reset_index()


def loso_tables(rows: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strict-LOSO macro NMAE.

    NMAE is averaged over the valid targets of each excluded solver, then with
    equal weight over the excluded solvers within each seed, then over seeds.

    Returns:
        ``(summary, by_solver)`` data frames.
    """
    data = rows[rows.valid_macro]
    parts = []
    for family in ("seen", "withheld", "overall"):
        subset = data if family == "overall" else data[data.family == family]
        grouped = subset.groupby(["method", "fold", "seed", "budget"]).nmae.mean().reset_index()
        grouped["family"] = family
        parts.append(grouped)
    per_solver = pd.concat(parts, ignore_index=True)
    per_seed = per_solver.groupby(["method", "family", "seed", "budget"]).nmae.mean().reset_index()
    summary = per_seed.groupby(["method", "family", "budget"]).nmae.agg(
        mean="mean", std="std").reset_index()
    by_solver = per_solver.groupby(["method", "family", "fold", "budget"]).nmae.agg(
        mean="mean", std="std").reset_index()
    return summary, by_solver


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman rank correlation of two flattened arrays (average ranks)."""
    return float(spearmanr(np.ravel(first), np.ravel(second)).statistic)


def neighbour_recall(first: np.ndarray, second: np.ndarray, k: int = 10) -> np.ndarray:
    """Fraction of each query's ``k`` nearest references kept by a second distance.

    Neighbours are taken with a stable sort, so ties follow reference order.
    """
    a = np.argsort(first, axis=1, kind="stable")[:, :k]
    b = np.argsort(second, axis=1, kind="stable")[:, :k]
    return (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)


def potentialness(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fraction of strategic payoff energy in the potential subspace.

    The non-strategic component (each player's payoff averaged over their own
    actions) is removed first; the remainder is projected orthogonally on the
    potential subspace of the Candogan et al. (2011) decomposition.
    """
    n = a.shape[1]
    columns = []
    for i in range(n * n):
        phi = np.eye(n * n)[i].reshape(n, n)
        columns.append(np.r_[(phi - phi.mean(0)).ravel(), (phi - phi.mean(1)[:, None]).ravel()])
    basis = np.array(columns).T
    projection = basis @ np.linalg.pinv(basis)
    strategic = np.concatenate([(a - a.mean(1, keepdims=True)).reshape(len(a), -1),
                                (b - b.mean(2, keepdims=True)).reshape(len(b), -1)], axis=1)
    energy = np.sum(strategic ** 2, axis=1)
    return np.divide(np.sum((strategic @ projection) ** 2, axis=1), energy,
                     out=np.zeros(len(a)), where=energy > 1e-20)


def failure_metrics(label: np.ndarray, score: np.ndarray,
                    weight: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Tie-aware average precision and top-fraction failure coverage.

    Args:
        label: Binary failure indicator per query game.
        score: Risk score (higher means more likely to fail).
        weight: Optional per-game weights.

    Returns:
        ``ap``, ``auroc``, ``coverage10`` and ``coverage20``: the share of all
        failures among the 10% / 20% highest-risk games (ties broken by the
        input order, fractional at the boundary).
    """
    w = np.ones(len(label)) if weight is None else weight
    positive = np.sum(w * label)
    negative = np.sum(w * (1 - label))
    total = positive + negative
    order = np.argsort(-score, kind="stable")
    s, yp, ww = score[order], label[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(ww * yp)[ends]
    fp = np.cumsum(ww * (1 - yp))[ends]
    ap = (np.sum(np.diff(np.r_[0, tp]) * np.divide(tp, tp + fp, out=np.zeros_like(tp),
                                                    where=tp + fp > 0)) / positive
          if positive > 0 else np.nan)
    auroc = (np.sum(np.diff(np.r_[0, fp]) * (tp + np.r_[0, tp[:-1]]) / 2) / (positive * negative)
             if positive > 0 and negative > 0 else np.nan)
    result = dict(ap=ap, auroc=auroc)
    previous = np.r_[0, np.cumsum(ww)[:-1]]
    for fraction in (0.1, 0.2):
        chosen = np.clip(np.ceil(total * fraction) - previous, 0, ww)
        result[f"coverage{int(fraction * 100)}"] = (np.sum(chosen * yp) / positive
                                                    if positive > 0 else np.nan)
    return result
