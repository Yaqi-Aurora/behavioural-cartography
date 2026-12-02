"""Solver library, evaluation panel and vectorised trajectory simulation.

Seven learning primitives are run on every game with a fixed panel of
configurations (step sizes) and initial joint strategies.  The simulator below
is vectorised over games and initialisations; all arithmetic is float64 and
trajectories are stored as float32.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

SOLVERS: Tuple[str, ...] = (
    "gda",
    "mirror_entropic",
    "proximal_damped",
    "averaging_anchoring",
    "extragradient",
    "optimistic",
    "fictitious_play",
)
SOLVER_LABELS = {
    "gda": "GDA",
    "mirror_entropic": "EMD",
    "proximal_damped": "PD",
    "averaging_anchoring": "AA",
    "extragradient": "EG",
    "optimistic": "OG",
    "fictitious_play": "FP",
}
REFERENCE_STEP_SIZES = {
    "gda": 1.5,
    "mirror_entropic": 5.0,
    "proximal_damped": 5.0,
    "averaging_anchoring": 1.5,
    "extragradient": 1.0,
    "optimistic": 0.5,
    "fictitious_play": 1.0,
}
STEP_MULTIPLIERS = (0.25, 0.5, 1.0, 2.0, 4.0)
HORIZON = 200
SUMMARY_NAMES = (
    "auc200",
    "last20_gap",
    "late_motion",
    "late_motion_ratio",
    "late_recurrence",
    "late_reversal",
)


@dataclass(frozen=True)
class Condition:
    """One prescribed solver configuration.

    Attributes:
        condition_id: Position in the fixed 31-condition panel.
        solver: Solver name from ``SOLVERS``.
        step_size: Constant step size; ``None`` for fictitious play, whose
            1/t averaging has no step-size parameter.
        multiplier: Multiplier applied to the solver's reference step size.
    """

    condition_id: int
    solver: str
    step_size: Optional[float]
    multiplier: float


def conditions() -> List[Condition]:
    """Return the 31 prescribed solver configurations in their fixed order.

    Six solvers use five step sizes (0.25x to 4x their reference value);
    fictitious play has a single configuration.
    """
    rows: List[Condition] = []
    for solver in SOLVERS:
        multipliers = (1.0,) if solver == "fictitious_play" else STEP_MULTIPLIERS
        for multiplier in multipliers:
            step = None if solver == "fictitious_play" else (
                REFERENCE_STEP_SIZES[solver] * multiplier)
            rows.append(Condition(len(rows), solver, step, float(multiplier)))
    return rows


def solver_conditions(solver: str) -> List[Condition]:
    """Return the configurations of one solver in panel order."""
    return [row for row in conditions() if row.solver == solver]


def initial_panel(n: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Return the initial joint strategies (the K19 panel when ``n == 3``).

    The panel contains the uniform profile and, for peak values 0.9 and 0.6,
    every pure-action pair with the remaining mass spread uniformly.  For
    ``n == 3`` it is closed under action relabelling and player exchange.

    Args:
        n: Number of actions per player.

    Returns:
        Row-player and column-player initial strategies, shape ``(K, n)``.
    """
    if n < 2:
        raise ValueError("Require at least two actions")
    x, y = [np.full(n, 1 / n)], [np.full(n, 1 / n)]
    for peak in (0.9, 0.6):
        for i, j in itertools.product(range(n), repeat=2):
            a = np.full(n, (1 - peak) / (n - 1))
            b = np.full(n, (1 - peak) / (n - 1))
            a[i], b[j] = peak, peak
            x.append(a)
            y.append(b)
    return np.asarray(x), np.asarray(y)


def normalise_payoffs(a: np.ndarray, b: np.ndarray,
                      eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Centre each player's payoffs and apply one shared scale per game.

    The released corpus is already normalised; this helper is provided for
    placing new games in the atlas.

    Args:
        a: Row-player payoffs, shape ``(games, n, n)``.
        b: Column-player payoffs, shape ``(games, n, n)``.
        eps: Numerical floor for the scale.

    Returns:
        Normalised ``(a, b)`` as float32.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=(-2, -1), keepdims=True)
    b = b - b.mean(axis=(-2, -1), keepdims=True)
    scale = np.maximum(np.maximum(np.abs(a).max(axis=(-2, -1)),
                                  np.abs(b).max(axis=(-2, -1))), eps)
    return ((a / scale[..., None, None]).astype(np.float32),
            (b / scale[..., None, None]).astype(np.float32))


def _simplex_projection(values: np.ndarray) -> np.ndarray:
    """Project a batch of vectors onto the probability simplex."""
    ordered = np.sort(values, axis=1)[:, ::-1]
    cumulative = np.cumsum(ordered, axis=1)
    ranks = np.arange(1, values.shape[1] + 1, dtype=values.dtype)[None]
    valid = ordered * ranks > cumulative - 1.0
    rho = np.maximum(valid.sum(axis=1), 1)
    theta = (cumulative[np.arange(len(values)), rho - 1] - 1.0) / rho
    projected = np.maximum(values - theta[:, None], 0.0)
    return projected / np.maximum(projected.sum(axis=1, keepdims=True), 1e-12)


def exploitability(a: np.ndarray, b: np.ndarray, x: np.ndarray,
                   y: np.ndarray) -> np.ndarray:
    """Return the Nash gap (sum of both players' unilateral gains) for a batch."""
    row_values = np.einsum("bij,bj->bi", a, y, optimize=True)
    col_values = np.einsum("bji,bj->bi", b, x, optimize=True)
    row_current = np.sum(x * row_values, axis=1)
    col_current = np.sum(y * col_values, axis=1)
    return (np.maximum(row_values.max(axis=1) - row_current, 0.0)
            + np.maximum(col_values.max(axis=1) - col_current, 0.0))


def simulate(a_games: np.ndarray, b_games: np.ndarray, condition: Condition,
             initial_x: np.ndarray, initial_y: np.ndarray,
             horizon: int = HORIZON, return_states: bool = False):
    """Run one solver configuration on every game and initial strategy.

    Args:
        a_games: Row-player payoffs, shape ``(games, n, n)``.
        b_games: Column-player payoffs, shape ``(games, n, n)``.
        condition: The solver configuration.
        initial_x: Row-player initial strategies, shape ``(K, n)``.
        initial_y: Column-player initial strategies, shape ``(K, n)``.
        horizon: Number of solver updates.
        return_states: Also return the strategy trajectories.

    Returns:
        ``(gap, motion, summaries)`` with shapes ``(games, K, horizon + 1)``,
        ``(games, K, horizon)`` and ``(games, K, 6)`` (``SUMMARY_NAMES``), all
        float32; followed by ``states`` of shape ``(games, K, horizon + 1, 2n)``
        when ``return_states`` is set.
    """
    game_count = len(a_games)
    panel_size = len(initial_x)
    a = np.repeat(np.asarray(a_games, dtype=np.float64), panel_size, axis=0)
    b = np.repeat(np.asarray(b_games, dtype=np.float64), panel_size, axis=0)
    x = np.tile(np.asarray(initial_x, dtype=np.float64), (game_count, 1))
    y = np.tile(np.asarray(initial_y, dtype=np.float64), (game_count, 1))
    batch = len(x)
    rows, cols = x.shape[1], y.shape[1]
    states = np.empty((batch, horizon + 1, rows + cols), dtype=np.float32)
    gaps = np.empty((batch, horizon + 1), dtype=np.float32)
    states[:, 0, :rows] = x
    states[:, 0, rows:] = y
    gaps[:, 0] = exploitability(a, b, x, y)
    solver, alpha = condition.solver, condition.step_size
    previous_x_gradient = np.zeros_like(x)
    previous_y_gradient = np.zeros_like(y)
    x_anchor = np.full_like(x, 1.0 / rows)
    y_anchor = np.full_like(y, 1.0 / cols)
    x_average = x.copy()
    y_average = y.copy()
    for step in range(horizon):
        gradient_x = np.einsum("bij,bj->bi", a, y, optimize=True)
        gradient_y = np.einsum("bji,bj->bi", b, x, optimize=True)
        if solver == "gda":
            x_next = _simplex_projection(x + alpha * gradient_x)
            y_next = _simplex_projection(y + alpha * gradient_y)
        elif solver == "mirror_entropic":
            logits_x = alpha * gradient_x
            logits_y = alpha * gradient_y
            weights_x = x * np.exp(logits_x - logits_x.max(axis=1, keepdims=True))
            weights_y = y * np.exp(logits_y - logits_y.max(axis=1, keepdims=True))
            x_next = weights_x / np.maximum(weights_x.sum(axis=1, keepdims=True), 1e-300)
            y_next = weights_y / np.maximum(weights_y.sum(axis=1, keepdims=True), 1e-300)
        elif solver == "proximal_damped":
            x_proposal = _simplex_projection(x + alpha * gradient_x)
            y_proposal = _simplex_projection(y + alpha * gradient_y)
            x_next = _simplex_projection(0.5 * x + 0.5 * x_proposal)
            y_next = _simplex_projection(0.5 * y + 0.5 * y_proposal)
        elif solver == "averaging_anchoring":
            x_next = _simplex_projection(x + alpha * gradient_x + 0.25 * (x_anchor - x))
            y_next = _simplex_projection(y + alpha * gradient_y + 0.25 * (y_anchor - y))
            next_time = step + 1.0
            x_anchor = (step / next_time) * x_anchor + x_next / next_time
            y_anchor = (step / next_time) * y_anchor + y_next / next_time
        elif solver == "extragradient":
            x_half = _simplex_projection(x + alpha * gradient_x)
            y_half = _simplex_projection(y + alpha * gradient_y)
            half_gradient_x = np.einsum("bij,bj->bi", a, y_half, optimize=True)
            half_gradient_y = np.einsum("bji,bj->bi", b, x_half, optimize=True)
            x_next = _simplex_projection(x + alpha * half_gradient_x)
            y_next = _simplex_projection(y + alpha * half_gradient_y)
        elif solver == "optimistic":
            x_next = _simplex_projection(x + alpha * (2.0 * gradient_x - previous_x_gradient))
            y_next = _simplex_projection(y + alpha * (2.0 * gradient_y - previous_y_gradient))
            previous_x_gradient = gradient_x
            previous_y_gradient = gradient_y
        elif solver == "fictitious_play":
            row_values = np.einsum("bij,bj->bi", a, y_average, optimize=True)
            col_values = np.einsum("bji,bj->bi", b, x_average, optimize=True)
            x_response = np.zeros_like(x)
            y_response = np.zeros_like(y)
            x_response[np.arange(batch), row_values.argmax(axis=1)] = 1.0
            y_response[np.arange(batch), col_values.argmax(axis=1)] = 1.0
            next_time = step + 1.0
            x_next = (step / next_time) * x_average + x_response / next_time
            y_next = (step / next_time) * y_average + y_response / next_time
            x_average = x_next
            y_average = y_next
        else:
            raise KeyError(solver)
        x, y = x_next, y_next
        states[:, step + 1, :rows] = x
        states[:, step + 1, rows:] = y
        gaps[:, step + 1] = exploitability(a, b, x, y)
    summaries, motion = trajectory_summaries(states, gaps)
    shape = (game_count, panel_size)
    result = (gaps.reshape(shape + (horizon + 1,)),
              motion.reshape(shape + (horizon,)),
              summaries.reshape(shape + (len(SUMMARY_NAMES),)))
    if return_states:
        return result + (states.reshape(shape + (horizon + 1, rows + cols)),)
    return result


def trajectory_summaries(states: np.ndarray,
                         gaps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute movement and the six run-level summaries.

    Args:
        states: float32 strategy trajectories, shape ``(runs, T + 1, 2n)``.
        gaps: float32 Nash gaps, shape ``(runs, T + 1)``.

    Returns:
        ``(summaries, motion)``: float32 arrays of shape ``(runs, 6)`` and
        ``(runs, T)``.  Movement is the mean of both players' total-variation
        steps.  Late recurrence counts returns within distance 0.02 after at
        least 10 steps and 0.05 travelled movement in the last 80 steps; late
        reversal is the fraction of adjacent valid updates with negative inner
        product in the last 80 updates.
    """
    horizon = gaps.shape[1] - 1
    batch = len(gaps)
    delta = np.diff(states, axis=1).astype(np.float64)
    motion = (np.abs(delta).sum(axis=2) / 4.0).astype(np.float32)
    late_motion = motion[:, -40:].mean(axis=1)
    early_motion = motion[:, :40].mean(axis=1)
    late_ratio = late_motion / np.maximum(early_motion, 1e-7)
    late_delta = delta[:, -80:]
    norms = np.linalg.norm(late_delta, axis=2)
    valid = (norms[:, 1:] > 1e-7) & (norms[:, :-1] > 1e-7)
    dot = np.sum(late_delta[:, 1:] * late_delta[:, :-1], axis=2)
    reversal = ((dot < 0) & valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    late_states = states[:, -81:].astype(np.float64)
    travelled_path = np.concatenate(
        [np.zeros((batch, 1)), np.cumsum(motion[:, -80:], axis=1)], axis=1)
    recurrence_hits = np.zeros((batch, 81), dtype=bool)
    for lag in range(10, 81):
        separation = np.abs(late_states[:, lag:] - late_states[:, :-lag]).sum(axis=2) / 4.0
        travelled = travelled_path[:, lag:] - travelled_path[:, :-lag]
        recurrence_hits[:, lag:] |= (separation <= 0.02) & (travelled >= 0.05)
    recurrence = recurrence_hits[:, 10:].mean(axis=1)
    summaries = np.stack([
        np.trapz(gaps, axis=1) / horizon,
        gaps[:, -20:].mean(axis=1),
        late_motion,
        late_ratio,
        recurrence,
        reversal,
    ], axis=1).astype(np.float32)
    return summaries, motion
