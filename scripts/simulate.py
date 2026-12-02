"""Run the solver panel and compute behavioural distances to the reference games.

Stage ``references`` simulates the 2,048 TRAIN label-pool games, fits the TRAIN
signal scales and keeps the sorted responses of the 920 reference games
(512 landmarks and every labelled game).  Stage ``distances`` simulates every
game set and stores, per solver, float32 distances to the references and the
run-level summaries.  Both stages resume after interruption.

Usage:
    python scripts/simulate.py --workdir outputs --workers 8
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavioural_cartography import data  # noqa: E402
from behavioural_cartography.distance import (  # noqa: E402
    SIGNALS, accumulated_mean, fit_signal_scales, solver_distance, sorted_responses)
from behavioural_cartography.solvers import (  # noqa: E402
    SOLVERS, SUMMARY_NAMES, initial_panel, simulate, solver_conditions)

CHUNK = 256
SETS = ("recogniser", "test", "families", "path")
FLOAT64_SETS = ("families", "path")


def run_panel(a: np.ndarray, b: np.ndarray) -> dict:
    """Simulate every configuration; return per-solver lists of arrays."""
    x0, y0 = initial_panel(a.shape[1])
    out = {}
    for solver in SOLVERS:
        parts = [simulate(a, b, condition, x0, y0) for condition in solver_conditions(solver)]
        out[solver] = {"gap": [p[0] for p in parts], "motion": [p[1] for p in parts],
                       "summaries": [p[2] for p in parts]}
    return out


def references_stage(work: Path) -> None:
    """Fit TRAIN scales and store sorted reference responses."""
    out = work / "references"
    if (out / "complete.json").exists():
        print("references: complete", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    panel, protocol = data.panel_payoffs(), data.protocol()
    train = protocol["panel_train"]
    collected = {s: {"gap": [], "motion": []} for s in SOLVERS}
    started = time.time()
    for start in range(0, len(train), CHUNK):
        ids = train[start:start + CHUNK]
        responses = run_panel(panel["a"][ids], panel["b"][ids])
        for solver in SOLVERS:
            for signal in SIGNALS:
                collected[solver][signal].append(responses[solver][signal])
        print(f"references: TRAIN games {start + len(ids)}/{len(train)} "
              f"({time.time() - started:.0f}s)", flush=True)
    train_responses = {
        solver: {signal: [np.concatenate([chunk[c] for chunk in collected[solver][signal]])
                          for c in range(len(solver_conditions(solver)))]
                 for signal in SIGNALS}
        for solver in SOLVERS}
    scales = fit_signal_scales(train_responses)
    (out / "scales.json").write_text(json.dumps(scales, indent=2))
    refs = data.references()
    position = {int(p): i for i, p in enumerate(train)}
    rows = np.array([position[int(p)] for p in refs])
    for solver in SOLVERS:
        for signal in SIGNALS:
            values = sorted_responses([part[rows] for part in train_responses[solver][signal]])
            np.save(out / f"{solver}_{signal}.npy", values)
    (out / "complete.json").write_text(json.dumps(dict(references=int(len(refs)), seconds=time.time() - started)))
    print("references: scales and sorted reference responses written", flush=True)


def _open(path: Path, shape: tuple, dtype) -> np.memmap:
    if not path.exists():
        np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape).flush()
    return np.load(path, mmap_mode="r+")


def distance_job(job: tuple) -> str:
    """Simulate one chunk of a game set and write its distances and summaries."""
    work, name, start = Path(job[0]), job[1], job[2]
    folder = work / "responses" / name
    marker = folder / "done" / f"{start:06d}"
    if marker.exists():
        return f"{name} {start}: reused"
    tick = time.time()
    games = data.game_sets()[name]
    stop = min(start + CHUNK, len(games["a"]))
    responses = run_panel(games["a"][start:stop], games["b"][start:stop])
    scales = json.loads((work / "references" / "scales.json").read_text())
    per_solver = []
    panel_rows = None
    if name == "recogniser":
        panel_position = {int(r): i for i, r in enumerate(data.protocol()["panel_games"])}
        panel_rows = [(r - start, panel_position[r]) for r in range(start, stop) if r in panel_position]
    for solver in SOLVERS:
        query = {s: sorted_responses(responses[solver][s]) for s in SIGNALS}
        reference = {s: np.load(work / "references" / f"{solver}_{s}.npy", mmap_mode="r") for s in SIGNALS}
        distance = solver_distance(query, reference, scales[solver])
        per_solver.append(distance)
        out = np.load(folder / f"distance_{solver}.npy", mmap_mode="r+")
        out[start:stop] = distance.astype(np.float32)
        out.flush()
        summaries = np.load(folder / f"summaries_{solver}.npy", mmap_mode="r+")
        summaries[start:stop] = np.concatenate(responses[solver]["summaries"], axis=1)
        summaries.flush()
        if name in FLOAT64_SETS:
            exact = np.load(folder / f"distance64_{solver}.npy", mmap_mode="r+")
            exact[start:stop] = distance
            exact.flush()
        if panel_rows:
            exact = np.load(folder / f"panel_distance64_{solver}.npy", mmap_mode="r+")
            for local, panel_index in panel_rows:
                exact[panel_index] = distance[local]
            exact.flush()
    if name == "recogniser":
        full = np.load(folder / "map_full.npy", mmap_mode="r+")
        full[start:stop] = accumulated_mean(per_solver, len(SOLVERS)).astype(np.float32)
        full.flush()
    marker.parent.mkdir(exist_ok=True)
    marker.write_text(f"{time.time() - tick:.1f}")
    return f"{name} {start}-{stop}: {time.time() - tick:.0f}s"


def distances_stage(work: Path, workers: int) -> None:
    """Simulate all game sets in parallel chunks."""
    refs = len(data.references())
    panel = len(data.protocol()["panel_games"])
    jobs = []
    for name in SETS:
        count = len(data.game_sets()[name]["a"])
        folder = work / "responses" / name
        folder.mkdir(parents=True, exist_ok=True)
        for solver in SOLVERS:
            runs = 19 * len(solver_conditions(solver))
            _open(folder / f"distance_{solver}.npy", (count, refs), np.float32)
            _open(folder / f"summaries_{solver}.npy", (count, runs, len(SUMMARY_NAMES)), np.float32)
            if name in FLOAT64_SETS:
                _open(folder / f"distance64_{solver}.npy", (count, refs), np.float64)
            if name == "recogniser":
                _open(folder / f"panel_distance64_{solver}.npy", (panel, refs), np.float64)
        if name == "recogniser":
            _open(folder / "map_full.npy", (count, refs), np.float32)
        jobs += [(str(work), name, start) for start in range(0, count, CHUNK)]
    started = time.time()
    with get_context("spawn").Pool(workers) as pool:
        for i, message in enumerate(pool.imap_unordered(distance_job, jobs), 1):
            print(f"[{i}/{len(jobs)} {time.time() - started:.0f}s] {message}", flush=True)
    (work / "responses" / "complete.json").write_text(json.dumps(dict(jobs=len(jobs))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--stage", choices=("references", "distances", "all"), default="all")
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("references", "all"):
        references_stage(args.workdir)
    if args.stage in ("distances", "all"):
        distances_stage(args.workdir, args.workers)


if __name__ == "__main__":
    main()
