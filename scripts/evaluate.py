"""Compute the main-text results of the paper from the trained atlases.

Every result is written as a CSV file under ``<workdir>/results`` and the
headline numbers are collected in ``<workdir>/results/summary.json``.

Results (paper section / figure):
    agreement  Fig. 2: cross-solver agreement of behavioural distances
    geometry   Sec. 4.2: distance-order preservation and neighbour recall
    transfer   Fig. 3 and Sec. 4.1/4.3: full-library and strict LOSO transfer
    paired     Sec. 4.3: transfer when two related solvers are excluded
    fields     Fig. 4: low-gap and late-gap dispersion fields on TEST
    path       Fig. 5: GDA recurrence along the zero-sum/common-interest path
    utility    Fig. 6: within-potentialness neighbours and failure localisation
    families   Fig. 1: recurrence readout on the structural-family games

Usage:
    python scripts/evaluate.py --workdir outputs            # everything
    python scripts/evaluate.py --workdir outputs transfer   # one result
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # single-threaded BLAS keeps results deterministic

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavioural_cartography import data  # noqa: E402
from behavioural_cartography.evaluation import (  # noqa: E402
    SEEN, TARGETS, WITHHELD, failure_metrics, full_library_table, knn_median, loso_tables,
    neighbour_recall, nmae_rows, potentialness, spearman)
from behavioural_cartography.mds import LandmarkMDS  # noqa: E402
from behavioural_cartography.solvers import SOLVERS, SUMMARY_NAMES  # noqa: E402

COLUMNS = [SUMMARY_NAMES.index(name) for name in TARGETS]


class Workspace:
    """Lazy access to pipeline outputs."""

    def __init__(self, work: Path) -> None:
        self.work = work
        self.results = work / "results"
        self.results.mkdir(parents=True, exist_ok=True)
        self.protocol = data.protocol()
        self.refs = data.references()
        self.panel_games = self.protocol["panel_games"]
        self.landmarks = self.protocol["landmarks"]
        self.lm_cols = np.searchsorted(self.refs, self.landmarks)
        self.train = self.protocol["panel_train"]

    def summaries(self, name: str, solver: str) -> np.ndarray:
        return np.load(self.work / "responses" / name / f"summaries_{solver}.npy", mmap_mode="r")

    def panel_summaries(self, solver: str) -> np.ndarray:
        return np.asarray(self.summaries("recogniser", solver)[self.panel_games])

    def panel_targets(self, solver: str) -> np.ndarray:
        """Panel-mean targets of the 2,560 panel games, one column per TARGETS."""
        runs = self.panel_summaries(solver)
        return np.column_stack([runs[..., c].mean(axis=1) for c in COLUMNS])

    def test_targets(self, solver: str) -> np.ndarray:
        return np.asarray(self.summaries("test", solver)).mean(axis=1)[:, COLUMNS]

    def test_distance(self, solver: str) -> np.ndarray:
        return np.load(self.work / "responses/test" / f"distance_{solver}.npy", mmap_mode="r")

    def atlas(self, fold: str, name: str) -> np.ndarray:
        return np.load(self.work / "atlas" / fold / f"{name}.npy")

    def learned(self, fold: str, seed: int, name: str) -> np.ndarray:
        values = np.load(self.work / "models" / fold / f"seed_{seed}" / f"{name}.npy")
        return values[self.panel_games] if name == "recogniser" else values

    def save(self, name: str, frame: pd.DataFrame) -> pd.DataFrame:
        frame.to_csv(self.results / f"{name}.csv", index=False)
        return frame


def _fold_targets(ws: Workspace, solvers):
    y = np.column_stack([ws.panel_targets(s) for s in solvers])
    ty = np.column_stack([ws.test_targets(s) for s in solvers])
    names = [f"{s}:{t}" for s in solvers for t in TARGETS]
    families = (["seen"] * len(SEEN) + ["withheld"] * len(WITHHELD)) * len(solvers)
    return y, ty, names, families


def transfer(ws: Workspace) -> dict:
    """Fig. 3: k=10 median readouts of Raw, Oracle and Atlas on TEST."""
    rows = []
    for fold in ("full",) + data.LOSO_FOLDS:
        solvers = SOLVERS if fold == "full" else data.excluded_solvers(fold)
        y, ty, names, families = _fold_targets(ws, solvers)
        raw = ws.atlas(fold, "test_raw")
        oracle_test, oracle_panel = ws.atlas(fold, "test_oracle"), ws.atlas(fold, "panel_oracle")
        for seed in data.SEEDS:
            atlas_test, atlas_panel = ws.learned(fold, seed, "test"), ws.learned(fold, seed, "recogniser")
            for budget in data.BUDGETS:
                chosen = data.labels(seed, budget)
                distances = dict(raw=raw[:, np.searchsorted(ws.refs, chosen)],
                                 oracle=cdist(oracle_test, oracle_panel[chosen]),
                                 atlas=cdist(atlas_test, atlas_panel[chosen]))
                for method, distance in distances.items():
                    prediction, _ = knn_median(distance, y[chosen])
                    rows += nmae_rows(prediction, ty, y[chosen], y, names, families, fold=fold,
                                      method=method, seed=seed, budget=budget)
    frame = ws.save("transfer_per_target", pd.DataFrame(rows))
    full = ws.save("transfer_full_library", full_library_table(frame[frame.fold == "full"]))
    loso, by_solver = loso_tables(frame[frame.fold != "full"])
    ws.save("transfer_loso", loso)
    ws.save("transfer_loso_by_solver", by_solver)
    pick = lambda t, m, f, b: float(t[(t.method == m) & (t.family == f) & (t.budget == b)]["mean"].iloc[0])
    return {"loso_overall_nmae_205": {m: pick(loso, m, "overall", 205) for m in ("raw", "oracle", "atlas")},
            "full_withheld_nmae_205": {m: pick(full, m, "withheld", 205) for m in ("raw", "oracle", "atlas")}}


def paired(ws: Workspace) -> dict:
    """Paired exclusion: GDA/AA, EG/OG and EMD/PD removed together."""
    rows = []
    for fold in data.PAIRS:
        raw = ws.atlas(fold, "test_raw")
        oracle_test, oracle_panel = ws.atlas(fold, "test_oracle"), ws.atlas(fold, "panel_oracle")
        for solver in data.excluded_solvers(fold):
            y, ty, names, families = _fold_targets(ws, (solver,))
            for seed in data.SEEDS:
                atlas_test, atlas_panel = ws.learned(fold, seed, "test"), ws.learned(fold, seed, "recogniser")
                for budget in data.BUDGETS:
                    ids = data.labels(seed, budget)
                    distances = dict(raw=raw[:, np.searchsorted(ws.refs, ids)],
                                     oracle=cdist(oracle_test, oracle_panel[ids]),
                                     atlas=cdist(atlas_test, atlas_panel[ids]))
                    for method, distance in distances.items():
                        prediction, _ = knn_median(distance, y[ids])
                        rows += nmae_rows(prediction, ty, y[ids], y, names, families, fold=fold,
                                          solver=solver, method=method, seed=seed, budget=budget)
    frame = ws.save("paired_per_target", pd.DataFrame(rows))
    per_seed = frame[frame.valid_macro].groupby(["fold", "solver", "method", "seed", "budget"]).nmae.mean()
    table = per_seed.groupby(["fold", "solver", "method", "budget"]).agg(["mean", "std"]).reset_index()
    ws.save("paired_exclusion", table)
    return {"paired_atlas_nmae_205": {r.solver: float(r["mean"]) for _, r in table[
        (table.method == "atlas") & (table.budget == 205)].iterrows()}}


def agreement(ws: Workspace) -> dict:
    """Fig. 2: Spearman correlation between solver-specific distances."""
    ranks = [pd.Series(np.asarray(ws.test_distance(s))[:, ws.lm_cols].ravel()).rank().to_numpy()
             for s in SOLVERS]
    matrix = pd.DataFrame(np.corrcoef(ranks), index=SOLVERS, columns=SOLVERS)
    matrix.to_csv(ws.results / "solver_agreement.csv")
    return {"solver_agreement_gda_aa": float(matrix.loc["gda", "averaging_anchoring"])}


def geometry(ws: Workspace) -> dict:
    """Sec. 4.2: distance-order preservation (TEST x landmarks) and Recall@10."""
    rows = []
    raw = ws.atlas("full", "test_raw")[:, ws.lm_cols]
    panel_distance = ws.atlas("full", "panel_distance")
    for dim in (4, 8, 12, 24, 32):
        mds = LandmarkMDS.from_landmark_block(panel_distance, ws.landmarks, dim)
        z = mds.transform(raw).astype(np.float32)
        reference = mds.transform(panel_distance).astype(np.float32)
        rows.append(dict(comparison="d_beh vs z*", dimension=dim, seed=-1,
                         spearman=spearman(raw, cdist(z, reference[ws.landmarks]))))
    oracle_test, oracle_panel = ws.atlas("full", "test_oracle"), ws.atlas("full", "panel_oracle")
    for seed in data.SEEDS:
        learned = cdist(ws.learned("full", seed, "test"), ws.learned("full", seed, "recogniser")[ws.landmarks])
        rows.append(dict(comparison="d_beh vs z_hat", dimension=12, seed=seed, spearman=spearman(raw, learned)))
        rows.append(dict(comparison="z* vs z_hat", dimension=12, seed=seed,
                         spearman=spearman(cdist(oracle_test, oracle_panel[ws.landmarks]), learned)))
    frame = ws.save("geometry_spearman", pd.DataFrame(rows))
    # Recall@10 on the common pool of 920 TRAIN references, strict LOSO folds.
    order = np.argsort(data.game_sets()["test"]["name"], kind="stable")
    recall = []
    for fold in data.LOSO_FOLDS:
        solvers = data.included_solvers(fold)
        raw_fold = sum(np.asarray(ws.test_distance(s)[order], dtype=float) for s in solvers) / len(solvers)
        oracle = cdist(ws.atlas(fold, "test_oracle")[order], ws.atlas(fold, "panel_oracle")[ws.refs])
        for seed in data.SEEDS:
            atlas = cdist(ws.learned(fold, seed, "test")[order], ws.learned(fold, seed, "recogniser")[ws.refs])
            for pair, (left, right) in dict(raw_to_oracle=(raw_fold, oracle), raw_to_atlas=(raw_fold, atlas),
                                            oracle_to_atlas=(oracle, atlas)).items():
                recall.append(dict(fold=fold, seed=seed, pair=pair, recall10=float(neighbour_recall(left, right).mean())))
    recall = pd.DataFrame(recall)
    ws.save("neighbour_recall", recall)
    fold_means = recall.groupby(["pair", "fold"]).recall10.mean()
    learned = frame[frame.comparison == "d_beh vs z_hat"].spearman
    return {"spearman_d_beh_vs_z_star_12d": float(frame[(frame.comparison == "d_beh vs z*") & (frame.dimension == 12)].spearman.iloc[0]),
            "spearman_d_beh_vs_z_star_4d": float(frame[(frame.comparison == "d_beh vs z*") & (frame.dimension == 4)].spearman.iloc[0]),
            "spearman_d_beh_vs_z_hat": [float(learned.mean()), float(learned.std())],
            "recall10_range": {pair: [float(fold_means[pair].min()), float(fold_means[pair].max())]
                               for pair in ("raw_to_oracle", "raw_to_atlas")}}


def fields(ws: Workspace) -> dict:
    """Fig. 4: per-game low-gap proportion and late-gap dispersion on TEST."""
    train = ws.protocol["recogniser_train"]
    source = np.load(ws.work / "models/full/seed_0/recogniser.npy")[train].astype(np.float64)
    center = source.mean(axis=0)
    _, _, basis = np.linalg.svd(source - center, full_matrices=False)
    xy = (np.load(ws.work / "models/full/seed_0/test.npy") - center) @ basis[:2].T
    points, stats = dict(x=xy[:, 0], y=xy[:, 1]), []
    for solver in SOLVERS:
        gap = np.asarray(ws.summaries("test", solver))[..., SUMMARY_NAMES.index("last20_gap")]
        low = (gap <= 0.01).mean(axis=1)
        points[f"{solver}_low_gap_proportion"] = low
        points[f"{solver}_late_gap_sd"] = gap.std(axis=1)
        stats.append(dict(solver=solver, all_runs_low_gap_fraction=float((low == 1).mean()),
                          mean_low_gap_proportion=float(low.mean()), mean_late_gap_sd=float(gap.std(axis=1).mean())))
    ws.save("fields_points", pd.DataFrame(points))
    frame = ws.save("fields_statistics", pd.DataFrame(stats)).set_index("solver")
    return {"all_runs_low_gap_fraction": {s: float(frame.loc[s, "all_runs_low_gap_fraction"])
                                          for s in ("gda", "optimistic", "mirror_entropic")}}


def _path_means(runs: np.ndarray, conditions: int) -> np.ndarray:
    """Mean over initialisations within each condition, then over conditions."""
    per_condition = runs.reshape(len(runs), conditions, -1, runs.shape[-1])
    return np.mean([per_condition[:, c][:, :, COLUMNS].mean(1) for c in range(conditions)], axis=0)


def path(ws: Workspace) -> dict:
    """Fig. 5: measured GDA recurrence and atlas readouts along the path."""
    games = data.game_sets()["path"]
    column = TARGETS.index("late_recurrence")
    truth = _path_means(np.asarray(ws.summaries("path", "gda")), 5)[:, column]
    reference = _path_means(ws.panel_summaries("gda"), 5)[:, column]
    low, high = np.quantile(reference[ws.train], [0.1, 0.9])
    oracle = cdist(ws.atlas("full", "path_oracle"), ws.atlas("full", "panel_oracle_path_reference"))
    frame = dict(mixture=games["mixture"], measured=truth,
                 oracle=knn_median(oracle[:, ws.train], reference[ws.train], stable=True)[0])
    for seed in data.SEEDS:
        learned = cdist(ws.learned("full", seed, "path"), ws.learned("full", seed, "recogniser"))
        frame[f"learned_seed{seed}"] = knn_median(learned[:, ws.train], reference[ws.train], stable=True)[0]
    frame = pd.DataFrame(frame)
    frame["learned_mean"] = frame[[f"learned_seed{s}" for s in data.SEEDS]].mean(axis=1)
    frame["train_threshold"] = (low + high) / 2
    ws.save("controlled_path", frame)
    return {"path_gda_recurrence": frame[["mixture", "measured", "oracle", "learned_mean"]].round(4).to_dict("list")}


def utility(ws: Workspace) -> dict:
    """Fig. 6: (a) same-quartile neighbour discrepancy, (b) failure coverage."""
    tests = data.game_sets()["test"]
    order = np.argsort(tests["name"], kind="stable")
    panel = data.panel_payoffs()
    bounds = np.unique(np.quantile(potentialness(panel["a"], panel["b"])[ws.train], [0.25, 0.5, 0.75]))
    panel_bin = np.digitize(potentialness(panel["a"], panel["b"]), bounds)
    test_bin = np.digitize(potentialness(tests["a"][order], tests["b"][order]), bounds)
    within, failure = [], []
    for fold in data.LOSO_FOLDS:
        solver = data.excluded_solvers(fold)[0]
        y = ws.panel_targets(solver)
        runs = np.asarray(ws.summaries("test", solver))[order]
        late = runs[:, :, SUMMARY_NAMES.index("last20_gap")]
        test_gap, scale = late.mean(1), y[ws.train, 1].std()
        panel_fail = (ws.panel_summaries(solver)[:, :, SUMMARY_NAMES.index("last20_gap")] > 0.01).any(1)
        test_fail = (late > 0.01).any(1).astype(float)
        for seed in data.SEEDS:
            atlas_test = ws.learned(fold, seed, "test")[order]
            atlas_panel = ws.learned(fold, seed, "recogniser")
            ids = np.sort(data.labels(seed, 205))
            distance = cdist(atlas_test, atlas_panel[ids])
            for group in range(len(bounds) + 1):
                mask = test_bin == group
                in_bin = np.flatnonzero(panel_bin[ids] == group)
                k = min(10, len(in_bin))
                if not k:
                    continue
                random = np.abs(test_gap[mask, None] - y[ids[in_bin], 1]).mean(1) / scale
                nearest = ids[in_bin[np.argsort(distance[mask][:, in_bin], axis=1, kind="stable")[:, :k]]]
                gap = np.abs(test_gap[mask, None] - y[nearest, 1]).mean(1) / scale
                within.append(dict(fold=fold, seed=seed, group=group, n=int(mask.sum()),
                                   neighbour_gap=float(gap.mean()), random_gap=float(random.mean())))
            if solver not in ("mirror_entropic", "proximal_damped", "fictitious_play"):
                continue
            all_refs = cdist(atlas_test, atlas_panel[ws.refs])
            for budget in data.BUDGETS:
                chosen = np.sort(data.labels(seed, budget))
                nearest = np.argsort(all_refs[:, np.searchsorted(ws.refs, chosen)], axis=1, kind="stable")[:, :10]
                risk = panel_fail[chosen[nearest]].mean(1)
                failure.append(dict(fold=fold, seed=seed, budget=budget, prevalence=float(test_fail.mean()),
                                    **failure_metrics(test_fail, risk)))
    within = ws.save("within_potentialness", pd.DataFrame(within))
    weighted = within.assign(g=within.neighbour_gap * within.n, r=within.random_gap * within.n)
    share = weighted.groupby(["fold", "seed"])[["g", "r"]].sum()
    share = (1 - share.g / share.r).groupby("fold").agg(["mean", "std"]).reset_index()
    ws.save("within_potentialness_share_removed", share)
    failure = ws.save("failure_localisation", pd.DataFrame(failure))
    coverage = failure.groupby(["fold", "budget"])[["ap", "coverage20"]].agg(["mean", "std"])
    coverage.columns = ["_".join(c) for c in coverage.columns]
    ws.save("failure_localisation_summary", coverage.reset_index())
    return {"share_removed": dict(zip(share.fold, share["mean"].round(4))),
            "pd_coverage20_205": float(coverage.loc[("loso_proximal_damped", 205), "coverage20_mean"])}


def families(ws: Workspace) -> dict:
    """Fig. 1(c): GDA recurrence of held-out structural-family games."""
    games = data.game_sets()["families"]
    runs = np.asarray(ws.summaries("families", "gda")).astype(float)
    truth = runs.mean(axis=1)[:, SUMMARY_NAMES.index("late_recurrence")]
    spaces = {"oracle": ws.atlas("full", "families_oracle"),
              "learned": np.mean([np.load(ws.work / "models/full" / f"seed_{s}" / "families.npy")
                                  for s in data.SEEDS], axis=0).astype(np.float32)}
    evaluation, rows = games["evaluation"], []
    for seed in data.SEEDS:
        ids = games[f"labels_seed{seed}"]
        for method, values in spaces.items():
            prediction, _ = knn_median(cdist(values[evaluation], values[ids]), truth[ids], stable=True)
            rows.append(dict(method=method, seed=seed, mae=float(np.abs(prediction - truth[evaluation]).mean())))
    frame = pd.DataFrame(rows)
    summary = frame.groupby("method").mae.agg(["mean", "std"]).reset_index()
    ws.save("structural_families", summary)
    return {"families_recurrence_mae": dict(zip(summary.method, summary["mean"].round(4)))}


RESULTS = dict(agreement=agreement, geometry=geometry, transfer=transfer, paired=paired,
               fields=fields, path=path, utility=utility, families=families)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="*", metavar="RESULT",
                        help=f"subset of {', '.join(RESULTS)} (default: all)")
    parser.add_argument("--workdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    unknown = sorted(set(args.results) - set(RESULTS))
    if unknown:
        parser.error(f"unknown result(s): {', '.join(unknown)}")
    ws = Workspace(args.workdir)
    summary_path = ws.results / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in args.results or list(RESULTS):
        summary[name] = RESULTS[name](ws)
        print(name, json.dumps(summary[name], indent=1), flush=True)
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
