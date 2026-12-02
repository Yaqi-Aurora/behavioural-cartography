"""Released game data, evaluation protocol and atlas folds."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np

from .solvers import SOLVERS

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEEDS = (0, 1, 2)
BUDGETS = (20, 102, 205)
PAIRS = {
    "pair_gda_aa": ("gda", "averaging_anchoring"),
    "pair_eg_og": ("extragradient", "optimistic"),
    "pair_emd_pd": ("mirror_entropic", "proximal_damped"),
}
LOSO_FOLDS = tuple(f"loso_{solver}" for solver in SOLVERS)
FOLDS = ("full",) + LOSO_FOLDS + tuple(PAIRS)


def excluded_solvers(fold: str) -> tuple:
    """Solvers removed from atlas construction in a fold."""
    if fold == "full":
        return ()
    if fold.startswith("loso_"):
        return (fold[len("loso_"):],)
    return PAIRS[fold]


def included_solvers(fold: str) -> List[str]:
    """Solvers whose responses define the atlas of a fold, in panel order."""
    excluded = excluded_solvers(fold)
    return [solver for solver in SOLVERS if solver not in excluded]


def sampler_seed(fold: str, seed: int) -> int:
    """Mini-batch order seed used for the paper's recognisers."""
    if fold.startswith("loso_"):
        return seed + 17900 + 100 * SOLVERS.index(fold[len("loso_"):])
    return seed + 7900


def training_threads(fold: str) -> int:
    """Torch CPU threads used for the paper's recognisers."""
    return 1 if fold in PAIRS else 2


@lru_cache(maxsize=None)
def corpus() -> Dict[str, np.ndarray]:
    """The 35,804-game corpus: normalised 3x3 payoffs, names, roots and split."""
    with np.load(DATA_DIR / "corpus.npz") as raw:
        return {key: raw[key] for key in raw.files}


@lru_cache(maxsize=None)
def protocol() -> Dict[str, np.ndarray]:
    """Index sets of the evaluation protocol (see ``data/README.md``)."""
    with np.load(DATA_DIR / "protocol.npz") as raw:
        return {key: raw[key] for key in raw.files}


def labels(seed: int, budget: int) -> np.ndarray:
    """Labelled TRAIN games (positions in the panel) for a seed and budget."""
    return protocol()[f"labels_seed{seed}_budget{budget}"]


def references() -> np.ndarray:
    """Panel positions of all reference games: landmarks and labelled games."""
    p = protocol()
    parts = [p["landmarks"]] + [labels(s, b) for s in SEEDS for b in BUDGETS]
    return np.unique(np.concatenate(parts))


@lru_cache(maxsize=None)
def game_sets() -> Dict[str, Dict[str, np.ndarray]]:
    """Payoffs of every game set that the pipeline simulates.

    ``recogniser`` holds the 20,512 recogniser games (20,000 TRAIN and 512
    DEV; the 2,560-game panel is a subset), ``test`` the 5,371 TEST games,
    ``families`` the 577 structural-family games of Figure 1 and ``path`` the
    eleven zero-sum to common-interest games of Figure 5.
    """
    c, p = corpus(), protocol()
    sets = {
        "recogniser": dict(a=c["a"][p["recogniser_games"]], b=c["b"][p["recogniser_games"]]),
        "test": dict(a=c["a"][p["test_games"]], b=c["b"][p["test_games"]],
                     name=c["name"][p["test_games"]]),
    }
    with np.load(DATA_DIR / "structural_families.npz") as raw:
        sets["families"] = {key: raw[key] for key in raw.files}
    with np.load(DATA_DIR / "controlled_path.npz") as raw:
        sets["path"] = {key: raw[key] for key in raw.files}
    return sets


def panel_payoffs() -> Dict[str, np.ndarray]:
    """Payoffs of the 2,560 panel games (2,048 TRAIN label pool, 512 DEV)."""
    rec, p = game_sets()["recogniser"], protocol()
    return dict(a=rec["a"][p["panel_games"]], b=rec["b"][p["panel_games"]])
