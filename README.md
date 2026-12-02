# Behavioural cartography of games

Implementation of **[On the Geometry of Games and Their Solvers](https://arxiv.org/abs/2605.29919)**

Yaqi Sun*, Julian Ma*, Jing Peng, David Mguni (*equal contribution).

Behavioural cartography represents games through the learning dynamics they
induce. Solver responses define a behavioural distance, landmark MDS embeds
that distance in a 12-dimensional atlas, and a payoff-only encoder learns to
place new games in the atlas without running solvers.


## Installation

Python 3.8 or later; no GPU is required.

```bash
git clone https://github.com/Yaqi-Aurora/behavioural-cartography.git
cd behavioural-cartography
pip install -e .
```

Tested with Python 3.8.18, NumPy 1.23.5, SciPy 1.10.1, pandas 2.0.3,
and PyTorch 2.4.1 (CPU).

## Run the pipeline

From the repository root:

```bash
bash scripts/reproduce.sh
```

This runs simulation, atlas construction, recogniser training, and evaluation in sequence. Models are saved to `outputs/models/` and result tables to `outputs/results/`.

To adjust parallelism:

```bash
WORKERS=10 JOBS=5 bash scripts/reproduce.sh
```

The four stages can also be run individually:

```bash
python scripts/simulate.py --workers 10
python scripts/build_atlas.py
python scripts/train_recognisers.py --jobs 5
python scripts/evaluate.py
```

## Encode new games

The [encoder implementation](behavioural_cartography/recogniser.py) and
[training script](scripts/train_recognisers.py) are included here. After
training, load a local model to map 3×3 payoff matrices to atlas coordinates:

```python
import numpy as np
from behavioural_cartography.recogniser import load_recogniser, predict
from behavioural_cartography.solvers import normalise_payoffs

a = np.random.default_rng(0).normal(size=(5, 3, 3))  # row-player payoffs
b = np.random.default_rng(1).normal(size=(5, 3, 3))  # column-player payoffs
a, b = normalise_payoffs(a, b)
model, normalisation = load_recogniser("outputs/models/full/seed_0")
z = predict(model, normalisation, a, b)  # shape: (5, 12)
```

## Citation

```bibtex
@misc{sun2026geometry,
  title  = {On the Geometry of Games and Their Solvers},
  author = {Sun, Yaqi and Ma, Julian and Peng, Jing and Mguni, David},
  year   = {2026},
  eprint = {2605.29919},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2605.29919}
}
```

## License

[MIT](LICENSE).
