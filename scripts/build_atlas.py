"""Build the oracle atlas z* (landmark MDS) for every fold.

``full`` uses all seven solvers; ``loso_<solver>`` removes one solver and
``pair_*`` removes two related solvers before the distance and the MDS are
built.  For each fold this writes the MDS eigensystem, the coordinates of the
recogniser games (the recogniser's regression targets), the panel reference
coordinates and the TEST coordinates.  The full fold also places the
structural-family and controlled-path games.

Usage:
    python scripts/build_atlas.py --workdir outputs
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # single-threaded BLAS keeps results deterministic

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavioural_cartography import data  # noqa: E402
from behavioural_cartography.distance import mean_of_solvers  # noqa: E402
from behavioural_cartography.mds import LandmarkMDS  # noqa: E402

DIMENSION = 12


def load(work: Path, name: str, kind: str, solver: str, mmap: bool = True) -> np.ndarray:
    return np.load(work / "responses" / name / f"{kind}_{solver}.npy", mmap_mode="r" if mmap else None)


def build_fold(work: Path, fold: str, lm_cols: np.ndarray, landmarks: np.ndarray,
               panel_games: np.ndarray) -> None:
    """Fit and apply the MDS of one fold."""
    out = work / "atlas" / fold
    out.mkdir(parents=True, exist_ok=True)
    solvers = data.included_solvers(fold)
    test = [np.asarray(load(work, "test", "distance", s)) for s in solvers]
    if fold in data.PAIRS:
        # Paired folds average the stored float32 per-solver distances of the
        # recogniser games and fit the MDS on their landmark rows.
        source = sum(np.asarray(load(work, "recogniser", "distance", s)[:, lm_cols],
                                dtype=np.float64) for s in solvers) / len(solvers)
        mds = LandmarkMDS.from_landmark_block(source[panel_games], landmarks, DIMENSION)
        recogniser = mds.transform(source).astype(np.float32)
        panel = recogniser[panel_games]
        raw_test = sum(d.astype(np.float64) for d in test) / len(solvers)
        test_coordinates = mds.transform(raw_test[:, lm_cols])
    else:
        panel_distance = mean_of_solvers(
            [load(work, "recogniser", "panel_distance64", s)[:, lm_cols] for s in solvers]
        ).astype(np.float32)
        mds = LandmarkMDS.from_landmark_block(panel_distance, landmarks, DIMENSION)
        # Panel coordinates placed directly from the panel distances; used as
        # readout references for LOSO folds and for the geometry checks.
        panel_direct = mds.transform(panel_distance).astype(np.float32)
        if fold == "full":
            source = np.asarray(np.load(work / "responses/recogniser/map_full.npy", mmap_mode="r")[:, lm_cols])
            recogniser = mds.transform(source).astype(np.float32)
            panel = recogniser[panel_games]
        else:
            source = np.zeros((len(load(work, "recogniser", "distance", solvers[0])), len(lm_cols)))
            for s in solvers:
                source += np.asarray(load(work, "recogniser", "distance", s)[:, lm_cols]) / len(solvers)
            recogniser = mds.transform(source).astype(np.float32)
            panel = panel_direct
        np.save(out / "panel_distance.npy", panel_distance)
        np.save(out / "panel_oracle_direct.npy", panel_direct)
        raw_test = np.stack(test).mean(axis=0)
        test_coordinates = mds.transform(raw_test[:, lm_cols]).astype(np.float32)
    mds.save(out / "mds.npz")
    np.save(out / "recogniser_oracle.npy", recogniser)
    np.save(out / "panel_oracle.npy", panel)
    np.save(out / "test_raw.npy", raw_test)
    np.save(out / "test_oracle.npy", test_coordinates)
    print(f"{fold}: {len(solvers)} solvers, negative eigenvalue mass "
          f"{mds.negative_mass_fraction:.4f}", flush=True)


def place_extra_sets(work: Path, lm_cols: np.ndarray, landmarks: np.ndarray) -> None:
    """Place the structural-family and controlled-path games in the full atlas."""
    out = work / "atlas" / "full"
    panel_distance = np.load(out / "panel_distance.npy")
    mds = LandmarkMDS.load(out / "mds.npz")
    families = mean_of_solvers(
        [load(work, "families", "distance64", s)[:, lm_cols] for s in data.included_solvers("full")]
    ).astype(np.float32)
    np.save(out / "families_oracle.npy", mds.transform(families).astype(np.float32))
    # The controlled-path readout used a 32-dimensional fit of the same
    # landmark kernel; its first 12 axes are the 12-dimensional atlas.
    mds32 = LandmarkMDS.from_landmark_block(panel_distance, landmarks, 32)
    path = mean_of_solvers(
        [load(work, "path", "distance64", s)[:, lm_cols] for s in data.included_solvers("full")])
    np.save(out / "path_oracle.npy", mds32.transform(path).astype(np.float32)[:, :DIMENSION])
    np.save(out / "panel_oracle_path_reference.npy",
            mds32.transform(panel_distance.astype(np.float64))[:, :DIMENSION])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("outputs"))
    parser.add_argument("--folds", nargs="*", default=list(data.FOLDS))
    args = parser.parse_args()
    protocol = data.protocol()
    refs = data.references()
    landmarks = protocol["landmarks"]
    lm_cols = np.searchsorted(refs, landmarks)
    for fold in args.folds:
        build_fold(args.workdir, fold, lm_cols, landmarks, protocol["panel_games"])
    if "full" in args.folds:
        place_extra_sets(args.workdir, lm_cols, landmarks)


if __name__ == "__main__":
    main()
