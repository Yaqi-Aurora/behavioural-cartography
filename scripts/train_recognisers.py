"""Train the payoff-only recognisers (learned atlas z-hat) of every fold.

Each recogniser regresses the fold's oracle coordinates of the 20,000 TRAIN
recogniser games from their payoffs and is selected on the 512 DEV games.
Three seeds are trained per fold (33 models in total, about one to two CPU
minutes each).  Atlas coordinates of the panel, TEST, structural-family and
controlled-path games are written next to each model.

Usage:
    python scripts/train_recognisers.py --workdir outputs --jobs 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavioural_cartography import data  # noqa: E402
from behavioural_cartography.recogniser import predict, save_recogniser, train_recogniser  # noqa: E402


def train_job(job: tuple) -> str:
    """Train one fold/seed and export its coordinates."""
    work, fold, seed = Path(job[0]), job[1], job[2]
    out = work / "models" / fold / f"seed_{seed}"
    if (out / "complete.json").exists():
        return f"{fold} seed {seed}: reused"
    tick = time.time()
    protocol, sets = data.protocol(), data.game_sets()
    games = sets["recogniser"]
    coordinates = np.load(work / "atlas" / fold / "recogniser_oracle.npy")
    model, normalisation, history = train_recogniser(
        games["a"], games["b"], coordinates, protocol["recogniser_train"], protocol["recogniser_dev"],
        seed=seed, sampler_seed=data.sampler_seed(fold, seed), threads=data.training_threads(fold))
    save_recogniser(out, model, normalisation, history)
    np.save(out / "recogniser.npy", predict(model, normalisation, games["a"], games["b"]))
    np.save(out / "test.npy", predict(model, normalisation, sets["test"]["a"], sets["test"]["b"]))
    if fold == "full":
        np.save(out / "families.npy", predict(model, normalisation, sets["families"]["a"],
                                              sets["families"]["b"], batch_size=128))
        np.save(out / "path.npy", predict(model, normalisation, sets["path"]["a"],
                                          sets["path"]["b"], batch_size=len(sets["path"]["a"])))
    best = min(history, key=lambda row: row["dev_mse"])
    (out / "complete.json").write_text(json.dumps(dict(
        best_epoch=best["epoch"], dev_mse=best["dev_mse"], epochs=len(history),
        seconds=time.time() - tick)))
    return f"{fold} seed {seed}: best epoch {best['epoch']}, DEV MSE {best['dev_mse']:.5f} ({time.time() - tick:.0f}s)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path("outputs"))
    parser.add_argument("--folds", nargs="*", default=list(data.FOLDS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(data.SEEDS))
    parser.add_argument("--jobs", type=int, default=4, help="models trained in parallel")
    args = parser.parse_args()
    jobs = [(str(args.workdir), fold, seed) for fold in args.folds for seed in args.seeds]
    with get_context("spawn").Pool(args.jobs) as pool:
        for message in pool.imap_unordered(train_job, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
