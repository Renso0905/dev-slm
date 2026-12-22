"""Run all twelve independent early-start 1703 trajectories before any evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from multiprocessing import get_context
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v63_rescue import EVERY
from .v68b_train import LAST
from .v68k_train import locked
from .v69_train import prepare
from .v69b_train import fit
from .v69i_inputs import validate_inputs

PLAN = Path("reports/bi_liquid_v69i_plan.json")
LOCK = "73ae194bdbcef551695123812ea61b501983315804b8ea8bc3862a8b9ebf12a5"


def design():
    spec = locked(PLAN, LOCK)
    validate_inputs(spec)
    return spec


def checked_start(a, spec, pair):
    (ready,) = prepare(a, dict(spec, pairs=[pair]))
    require(_fingerprint(ready[1].core.match) == pair["matcher"], "Wrong fresh matcher")
    return ready


def validate_one(spec, pair, row):
    ages = {str(i) for i in range(EVERY, LAST + 1, EVERY)}
    require(
        row["initial"] == pair["start"] and row["matcher"] == pair["matcher"] and row["batches"] == pair["batches"],
        "Wrong training inputs",
    )
    require(
        row["targets"] == spec["generator"]["targets_per_trajectory"]
        and row["start_after"] == 0
        and row["schedule"] == spec["schedule_hash"],
        "Budget or schedule drift",
    )
    require(
        set(row["hashes"]) == set(row["losses"]) == ages
        and row["child"]["model"] == row["hashes"][str(LAST)]
        and all(isfinite(loss) for loss in row["losses"].values()),
        "Bad checkpoint history",
    )


def validate(spec, records):
    require(set(records) == {str(p["seed"]) for p in spec["pairs"]}, "Missing trajectory")
    for pair in spec["pairs"]:
        validate_one(spec, pair, records[str(pair["seed"])])
    for key in ("cpu", "cuda"):
        require(len({r["rng"][key] for r in records.values()}) == 12, "Repeated RNG")
    require(sum(r["targets"] for r in records.values()) == spec["training_targets"], "Total budget drift")
    require(len({v for r in records.values() for v in r["hashes"].values()}) == 288, "Reused checkpoint")


def train_one(a, seed):
    spec = design()
    pair = next(p for p in spec["pairs"] if p["seed"] == seed)
    _, initial, parent, x = checked_start(a, spec, pair)
    folder = a.out / str(seed)
    folder.mkdir()
    print(seed, "started", flush=True)
    row = fit(folder / spec["schedule"], initial, pair, x, spec["intervention"]["start_after"]["early"])
    require(_fingerprint(initial) == pair["start"] and _fingerprint(parent) == pair["parent"], "Changed parent")
    validate_one(spec, pair, row)
    print(seed, "verified", len(row["hashes"]), "snapshots", row["targets"], "targets", flush=True)
    return row


def run(a):
    spec = design()
    require(torch.__version__ == spec["generator"]["torch_version"], "Runtime drift")
    for pair in spec["pairs"]:
        checked_start(a, spec, pair)
    print("All twelve starts, budgets, streams and cue rules verified", flush=True)
    a.out.mkdir(parents=True)
    save(a.out / "plan.json", spec)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
        jobs = {str(p["seed"]): pool.submit(train_one, a, p["seed"]) for p in spec["pairs"]}
        records = {k: job.result() for k, job in jobs.items()}
    validate(spec, records)
    save(a.out / "verified.json", dict(plan_sha256=LOCK, records=records))
    print("Cohort verified", len(records), spec["training_targets"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "wheels", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
