"""Classical landmark MDS with its out-of-sample extension (oracle atlas z*)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


@dataclass
class LandmarkMDS:
    """Classical MDS fitted on landmark distances, extendable to new games."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    squared_row_mean: np.ndarray
    squared_grand_mean: float
    negative_mass_fraction: float

    @classmethod
    def fit(cls, distances: np.ndarray, max_dim: int = 12) -> "LandmarkMDS":
        """Fit the centred squared-distance kernel of the landmarks.

        Args:
            distances: Symmetric landmark distance matrix with zero diagonal.
            max_dim: Number of leading positive eigenpairs to keep.
        """
        if not np.isfinite(distances).all() or (distances < 0).any():
            raise ValueError("Distances must be finite and nonnegative")
        if not np.allclose(distances, distances.T) or not np.allclose(np.diag(distances), 0):
            raise ValueError("Landmark matrix must be symmetric with zero diagonal")
        squared = distances ** 2
        row = squared.mean(axis=1)
        grand = float(squared.mean())
        gram = -0.5 * (squared - row[:, None] - row[None, :] + grand)
        values, vectors = eigh(gram, check_finite=False)
        negative = float(np.abs(values[values < 0]).sum() / max(np.abs(values).sum(), 1e-12))
        order = np.flatnonzero(values > max(values[-1] * 1e-12, 1e-14))[::-1][:max_dim]
        vectors = vectors[:, order]
        # Eigenvector signs are arbitrary and can differ between LAPACK builds;
        # orient every axis so that its largest-magnitude loading is positive.
        signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
        return cls(values[order], vectors * signs, row, grand, negative)

    @classmethod
    def from_landmark_block(cls, distance_to_landmarks: np.ndarray,
                            landmarks: np.ndarray, max_dim: int = 12) -> "LandmarkMDS":
        """Fit from the landmark rows of a (games x landmarks) distance matrix.

        The block is symmetrised and its diagonal set to zero before fitting.
        """
        square = np.asarray(distance_to_landmarks[landmarks], dtype=np.float64)
        square = (square + square.T) / 2.0
        np.fill_diagonal(square, 0.0)
        return cls.fit(square, max_dim=max_dim)

    def transform(self, distances: np.ndarray) -> np.ndarray:
        """Place games from their distances to the fixed landmarks."""
        squared = distances ** 2
        gram = -0.5 * (squared - squared.mean(axis=1, keepdims=True)
                       - self.squared_row_mean[None, :] + self.squared_grand_mean)
        return (gram @ self.eigenvectors) / np.sqrt(self.eigenvalues)[None, :]

    def save(self, path: Path) -> None:
        """Save the fitted eigensystem."""
        np.savez(path, eigenvalues=self.eigenvalues, eigenvectors=self.eigenvectors,
                 squared_row_mean=self.squared_row_mean,
                 squared_grand_mean=np.asarray(self.squared_grand_mean),
                 negative_mass_fraction=np.asarray(self.negative_mass_fraction))

    @classmethod
    def load(cls, path: Path) -> "LandmarkMDS":
        """Load an eigensystem written by :meth:`save`."""
        with np.load(path) as raw:
            return cls(raw["eigenvalues"], raw["eigenvectors"], raw["squared_row_mean"],
                       float(raw["squared_grand_mean"]), float(raw["negative_mass_fraction"]))
