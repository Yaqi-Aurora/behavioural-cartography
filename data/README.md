# Data

All games are two-player 3x3 normal-form games stored as float32 payoff
matrices `a` (row player) and `b` (column player), indexed `[game, row action,
column action]`.  Solver trajectories are not stored: `scripts/simulate.py`
regenerates them deterministically from these payoffs.

## `corpus.npz`: the 35,804-game corpus

| Array | Shape | Content |
|---|---|---|
| `a`, `b` | (35804, 3, 3) | Payoffs, centred per player and divided by one shared scale per game (max absolute payoff 1). |
| `name` | (35804,) | Game identifier. |
| `root` | (35804,) | Generative root. Variants of one root never cross splits. |
| `split` | (35804,) | `train` (25,062 games), `dev` (5,371) or `test` (5,371), assigned by root. |

## `protocol.npz`: index sets of the evaluation protocol

| Array | Indexes into | Content |
|---|---|---|
| `recogniser_games` | corpus rows | The 20,512 recogniser games (20,000 TRAIN, 512 DEV), in pipeline order. |
| `recogniser_train`, `recogniser_dev` | `recogniser_games` | Recogniser training rows and the DEV rows used for checkpoint selection. |
| `panel_games` | `recogniser_games` | The 2,560-game panel: 2,048 TRAIN games (label pool) followed by the 512 DEV games. |
| `panel_train`, `panel_dev` | `panel_games` | `0..2047` and `2048..2559`. |
| `landmarks` | `panel_games` | The 512 TRAIN landmarks of the MDS atlas. |
| `labels_seed{s}_budget{b}` | `panel_games` | Labelled TRAIN games for seeds 0, 1, 2 and budgets 20, 102, 205. |
| `test_games` | corpus rows | The 5,371 TEST games. |

TRAIN signal scales, the landmark eigensystem and every readout use only TRAIN
games; TEST games are used for evaluation only.

## `structural_families.npz`: structural-family study (Figure 1)

577 separately generated games: 64 games from each of nine structural families
and one cyclic (rock-paper-scissors) game.  `family` gives the family,
`evaluation` the 144 held-out games (16 per non-cyclic family) and
`labels_seed{s}` the 205 labelled games of each label seed, drawn from the
remaining 432 non-cyclic games.

## `controlled_path.npz`: controlled structural path (Figure 5)

Eleven games `A = (1 - mixture) Z + mixture C`, `B = -(1 - mixture) Z + mixture C`
for `mixture = 0, 0.1, ..., 1`, interpolating between a zero-sum game (`Z`) and
a common-interest game (`C`).  The path games are not renormalised.
