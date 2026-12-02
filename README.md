# Behavioural cartography of games

Code for **On the Geometry of Games and Their Solvers**
(Yaqi Sun\*, Julian Ma\*, Jing Peng, David Mguni; \*equal contribution).

Behavioural cartography represents a two-player normal-form game by the
learning dynamics it induces.  Seven solver primitives (gradient
descent-ascent, entropic mirror descent, damped proximal, averaging/anchoring,
extragradient, optimistic gradient, fictitious play) are run on every game
with a fixed panel of 31 configurations and 19 initial strategies for 200
updates.  The method then builds three objects:

```
payoffs G  ->  behavioural distance d_beh  ->  oracle atlas z*(G)  ->  learned atlas z_hat(G)
               (W1 between time-indexed       (12-D landmark MDS)     (payoff-only recogniser,
                gap and movement responses)                            invariant to relabelling)
```

Frozen atlases are read out with a ten-nearest-neighbour median to predict
withheld behavioural properties (recurrence, reversal) and the behaviour of
solvers excluded from atlas construction.

## Contents

| Path | Purpose |
|---|---|
| `behavioural_cartography/solvers.py` | Solver library, the 31-configuration and 19-initialisation panel, vectorised simulation and run-level summaries |
| `behavioural_cartography/distance.py` | TRAIN signal scales and the behavioural distance |
| `behavioural_cartography/mds.py` | Landmark MDS and its out-of-sample extension (oracle atlas) |
| `behavioural_cartography/recogniser.py` | Invariant payoff encoder and its training (learned atlas) |
| `behavioural_cartography/evaluation.py` | kNN readout, NMAE, macro averages and the cartography metrics |
| `behavioural_cartography/data.py` | Released games, protocol indices and atlas folds |
| `scripts/` | The four pipeline stages below |
| `data/` | Game corpus, splits and evaluation indices (see `data/README.md`) |

The release covers our method's main-text results.  Baselines, plotting code,
trained weights and the cross-size experiment are not included; every result
is regenerated from the payoffs in `data/`.

## Installation

Python 3.8 or later:

```bash
pip install -e .
```

Tested with Python 3.8.18, NumPy 1.23.5, SciPy 1.10.1, pandas 2.0.3 and
PyTorch 2.4.1 (CPU).  No GPU is needed.

## Reproducing the paper

Run the four stages from the repository root.  Outputs go to `outputs/`.

```bash
python scripts/simulate.py --workers 10
python scripts/build_atlas.py
python scripts/train_recognisers.py --jobs 5
python scripts/evaluate.py
```

`--workers` and `--jobs` set the number of parallel processes; each stage
resumes where it stopped if interrupted.

| Stage | What it does | Time on a 14-core laptop CPU |
|---|---|---|
| `simulate.py` | Runs the 31-configuration x 19-initialisation panel for 200 updates on 26,471 games, fits the TRAIN signal scales and stores per-solver distances to the 920 reference games and run summaries (about 2 GB) | 11 min with 10 workers |
| `build_atlas.py` | Landmark MDS for the full atlas, the seven leave-one-solver-out (LOSO) atlases and the three paired-exclusion atlases | under 1 min |
| `train_recognisers.py` | 3 seeds x 11 atlases = 33 recognisers, 1 to 3 min each | 12 min with 5 parallel jobs |
| `evaluate.py` | All results below, as CSV files in `outputs/results/` | under 1 min |

### Results

The table compares the paper with a fresh run of the four commands above.
Raw-distance and oracle-atlas results are deterministic and identical to the
paper.  Learned-atlas results depend on recogniser training and are close to,
but not identical with, the paper's values (see
[Reproducibility](#reproducibility)).  Values are means over three seeds; NMAE
is lower-is-better, with 1 for the constant-median reference.

| Paper result | File in `outputs/results/` | Paper | This code |
|---|---|---|---|
| Fig. 1(c): MAE of GDA recurrence on 144 held-out structural-family games, oracle / learned atlas | `structural_families.csv` | 0.029 / 0.049 | 0.029 / 0.057 |
| Fig. 2: cross-solver agreement of behavioural distances | `solver_agreement.csv` | Spearman matrix | identical |
| Sec. 4.1: source-only raw distance, strict LOSO NMAE, 205 labels | `transfer_loso.csv` | 0.620 | 0.620 |
| Sec. 4.2: Spearman between d_beh and oracle-atlas distances, 12-D / 4-D | `geometry_spearman.csv` | 0.994 / 0.987 | 0.994 / 0.987 |
| Sec. 4.2: Spearman between d_beh and learned-atlas distances | `geometry_spearman.csv` | 0.900 ± 0.013 | 0.902 ± 0.027 |
| Sec. 4.2: share of each TEST game's ten raw-distance neighbours kept by the oracle / learned atlas (strict LOSO, 920 TRAIN references) | `neighbour_recall.csv` | 61-62% / 18-25% | 61-62% / 18-26% |
| Fig. 3: strict LOSO NMAE at 205 labels, learned / oracle atlas | `transfer_loso.csv` | 0.694 / 0.613 | 0.692 / 0.613 |
| Fig. 3: full-library NMAE on withheld behaviours at 205 labels, learned / oracle atlas | `transfer_full_library.csv` | 0.745 / 0.665 | 0.747 / 0.665 |
| Sec. 4.3: paired exclusion, learned-atlas NMAE at 205 labels (GDA, AA, EG, OG, EMD, PD) | `paired_exclusion.csv` | 0.556, 0.516, 0.705, 0.494, 0.970, 0.927 | 0.570, 0.525, 0.710, 0.466, 0.974, 0.940 |
| Fig. 4: TEST games where every run reaches the low-gap criterion, GDA / OG / EMD | `fields_statistics.csv` | 65.6% / 28.8% / 83.8% | identical |
| Fig. 5: GDA recurrence along the zero-sum to common-interest path | `controlled_path.csv` | drop between mixture 0.4 and 0.5 | measured curve identical, oracle curve within 0.001, learned curve within training variation |
| Fig. 6(a): random same-quartile discrepancy removed, GDA / AA / EG / OG | `within_potentialness_share_removed.csv` | 51% / 54% / 52% / 51% | 50% / 54% / 52% / 50% |
| Fig. 6(b): PD failures among the 20% highest-risk TEST games, 205 labels | `failure_localisation_summary.csv` | 63% | 62% |

`outputs/results/` also contains the per-target scores
(`transfer_per_target.csv`, `paired_per_target.csv`), per-solver LOSO
results, the field values and 2-D projection behind Figure 4, and
`summary.json` with the headline numbers.

### Reproducibility

Solver trajectories, TRAIN scales and behavioural distances computed by this
code are bitwise identical to those behind the paper; oracle-atlas
coordinates agree up to the sign of each axis and float32 rounding.  The one
exception is the controlled path of Figure 5, whose reference-step runs the
paper took from an earlier per-game implementation of the same solvers.
Applying `evaluate.py` to the paper's own recognisers reproduces the numbers
in the table above.  Given the paper's oracle coordinates as targets, the
training code reproduces the paper's recogniser checkpoints bit for bit on the
same machine (checked for the full, LOSO and paired atlases).

MDS axis signs are arbitrary: the paper's runs kept the signs returned by
LAPACK, which change with the BLAS build and thread count, whereas this code
orients every axis so that its largest landmark loading is positive.  Fresh
recognisers are therefore trained on sign-flipped targets and differ from the
paper's checkpoints as another training run would.  All CPU stages fix their
thread counts, so repeated runs on one machine give identical results; other
hardware or library versions can change floating-point rounding slightly.

## Placing new games in the atlas

After training, a recogniser places any 3x3 game in the atlas from its payoffs
alone, without running solvers:

```python
import numpy as np
from behavioural_cartography.recogniser import load_recogniser, predict
from behavioural_cartography.solvers import normalise_payoffs

a = np.random.default_rng(0).normal(size=(5, 3, 3))  # row-player payoffs
b = np.random.default_rng(1).normal(size=(5, 3, 3))  # column-player payoffs
a, b = normalise_payoffs(a, b)
model, normalisation = load_recogniser("outputs/models/full/seed_0")
z = predict(model, normalisation, a, b)  # (5, 12) atlas coordinates
```

Behaviour of a new game can then be read out from its ten nearest labelled
games in the atlas (`evaluation.knn_median`).

## Citation

```bibtex
@misc{sun2026geometry,
  title  = {On the Geometry of Games and Their Solvers},
  author = {Sun, Yaqi and Ma, Julian and Peng, Jing and Mguni, David},
  year   = {2026}
}
```

## License

MIT (see `LICENSE`).
