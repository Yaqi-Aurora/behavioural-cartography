"""Payoff-only recogniser that places a game in the atlas (learned atlas z-hat).

The encoder treats a normal-form game as a bipartite action graph.  Shared
message passing, mean aggregation and a symmetric player readout make the
output invariant to action relabelling and to exchanging the two players.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn


def strategic_center_payoffs(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove payoff offsets that do not affect unilateral incentives."""
    return a - a.mean(dim=-2, keepdim=True), b - b.mean(dim=-1, keepdim=True)


class BehaviourGameEncoder(nn.Module):
    """Permutation- and player-exchange-invariant game encoder."""

    def __init__(self, hidden_dim: int = 128, latent_dim: int = 12,
                 message_passing_steps: int = 2) -> None:
        """Create the encoder.

        Args:
            hidden_dim: Width of edge, action and global states.
            latent_dim: Output dimension (the atlas dimension).
            message_passing_steps: Number of shared bipartite updates.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.message_passing_steps = int(message_passing_steps)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.message_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.global_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.latent_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, matrix_a: torch.Tensor, matrix_b: torch.Tensor) -> torch.Tensor:
        """Map payoffs of shape ``(batch, n, n)`` to ``(batch, latent_dim)``."""
        matrix_a, matrix_b = strategic_center_payoffs(matrix_a, matrix_b)
        row_edges = self.edge_mlp(torch.stack([matrix_a, matrix_b], dim=-1))
        column_edges = self.edge_mlp(torch.stack([matrix_b, matrix_a], dim=-1))
        row_states = row_edges.mean(dim=2)
        column_states = column_edges.mean(dim=1)
        for _ in range(self.message_passing_steps):
            batch_size, rows, columns, _ = row_edges.shape
            row_grid = row_states.unsqueeze(2).expand(batch_size, rows, columns, self.hidden_dim)
            column_grid = column_states.unsqueeze(1).expand(batch_size, rows, columns, self.hidden_dim)
            row_messages = self.message_mlp(
                torch.cat([row_grid, column_grid, row_edges], dim=-1)).mean(dim=2)
            column_messages = self.message_mlp(
                torch.cat([column_grid, row_grid, column_edges], dim=-1)).mean(dim=1)
            row_states = self.action_norm(
                row_states + self.update_mlp(torch.cat([row_states, row_messages], dim=-1)))
            column_states = self.action_norm(
                column_states + self.update_mlp(torch.cat([column_states, column_messages], dim=-1)))
        row_global = row_states.mean(dim=1)
        column_global = column_states.mean(dim=1)
        symmetric = torch.cat([row_global + column_global,
                               torch.abs(row_global - column_global)], dim=-1)
        return self.latent_head(self.global_norm(self.global_mlp(symmetric)))


class Recogniser(nn.Module):
    """Width-128, two-message-pass recogniser with a 12-dimensional output."""

    def __init__(self, dimension: int = 12) -> None:
        super().__init__()
        self.encoder = BehaviourGameEncoder(hidden_dim=128, latent_dim=dimension,
                                            message_passing_steps=2)

    def forward(self, matrix_a: torch.Tensor, matrix_b: torch.Tensor) -> torch.Tensor:
        return self.encoder(matrix_a, matrix_b)


def train_recogniser(a: np.ndarray, b: np.ndarray, coordinates: np.ndarray,
                     train_ids: np.ndarray, dev_ids: np.ndarray, seed: int,
                     sampler_seed: int, threads: int = 2, epochs: int = 80,
                     patience: int = 10, batch_size: int = 128,
                     log_every: Optional[int] = None) -> Tuple[Recogniser, Dict[str, np.ndarray], List[dict]]:
    """Regress standardised oracle coordinates from payoffs.

    Coordinates are standardised with TRAIN statistics.  AdamW (lr 1e-3,
    weight decay 1e-5) runs for at most ``epochs`` epochs; the checkpoint with
    the lowest DEV coordinate MSE is kept, stopping after ``patience`` epochs
    without improvement.

    Args:
        a: Row-player payoffs (float32), shape ``(games, n, n)``.
        b: Column-player payoffs (float32), shape ``(games, n, n)``.
        coordinates: float32 oracle coordinates of the same games.
        train_ids: Rows used for training.
        dev_ids: Rows used for checkpoint selection.
        seed: Seed for weight initialisation.
        sampler_seed: Seed of the mini-batch order generator.
        threads: Torch CPU threads (kept fixed for bitwise reproducibility).
        epochs: Maximum number of epochs.
        patience: Early-stopping patience.
        batch_size: Mini-batch size.
        log_every: Print progress every this many epochs.

    Returns:
        The best model, the normalisation ``{"center", "scale"}`` and the
        per-epoch history.
    """
    torch.set_num_threads(threads)
    coordinates = np.asarray(coordinates)
    center = coordinates[train_ids].mean(axis=0).astype(np.float32)
    scale = coordinates[train_ids].std(axis=0).astype(np.float32)
    scale[scale < 1e-7] = 1.0
    target = torch.from_numpy(((coordinates - center) / scale).astype(np.float32))
    ta, tb = torch.from_numpy(np.asarray(a)), torch.from_numpy(np.asarray(b))
    torch.manual_seed(seed)
    model = Recogniser(target.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    generator = np.random.default_rng(sampler_seed)
    best, stale, best_state, history = float("inf"), 0, None, []
    for epoch in range(epochs):
        if stale >= patience:
            break
        model.train()
        total = 0.0
        order = generator.permutation(train_ids)
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(ta[ids], tb[ids]) - target[ids]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite recogniser loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        model.eval()
        validation = 0.0
        with torch.no_grad():
            for start in range(0, len(dev_ids), 256):
                ids = dev_ids[start:start + 256]
                validation += float((model(ta[ids], tb[ids]) - target[ids]).square().sum())
        validation /= len(dev_ids) * target.shape[1]
        history.append(dict(epoch=epoch, train_mse=total / len(train_ids), dev_mse=validation))
        if validation < best - 1e-7:
            best, stale = validation, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if log_every and epoch % log_every == 0:
            print(f"  epoch {epoch:2d} train {history[-1]['train_mse']:.5f} dev {validation:.5f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(center=center, scale=scale), history


def predict(model: Recogniser, normalisation: Dict[str, np.ndarray], a: np.ndarray,
            b: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Return atlas coordinates (float32) for payoff matrices."""
    model.eval()
    ta, tb = torch.from_numpy(np.asarray(a)), torch.from_numpy(np.asarray(b))
    with torch.no_grad():
        values = np.concatenate([model(ta[i:i + batch_size], tb[i:i + batch_size]).numpy()
                                 for i in range(0, len(ta), batch_size)])
    return values * normalisation["scale"] + normalisation["center"]


def save_recogniser(directory: Path, model: Recogniser, normalisation: Dict[str, np.ndarray],
                    history: List[dict]) -> None:
    """Write ``model.pt``, ``normalisation.npz`` and ``history.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    np.savez(directory / "normalisation.npz", **normalisation)
    (directory / "history.json").write_text(json.dumps(history, indent=1))


def load_recogniser(directory) -> Tuple[Recogniser, Dict[str, np.ndarray]]:
    """Load a recogniser written by :func:`save_recogniser` (path or string)."""
    directory = Path(directory)
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model = Recogniser(state["encoder.latent_head.weight"].shape[0])
    model.load_state_dict(state)
    model.eval()
    with np.load(directory / "normalisation.npz") as raw:
        normalisation = {key: raw[key] for key in raw.files}
    return model, normalisation
