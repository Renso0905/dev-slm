"""Run the two fixed lookup schedules on three lineages within each fresh block."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v68k_train import locked
from .v69_train import prepare
from .v69b_train import ARMS, fit
from .v69b_train import validate as validate_pair

LOCK = "fd7455962c15c89b15f749da029733f12c9ab06f41ffb285152ee60faeaea5c2"
PLAN = Path("reports/bi_liquid_v69c_plan.json")


def design():
    return locked(PLAN, LOCK)


def pairs(block):
    common = {k: v for k, v in block.items() if k != "lineages"}
    return [dict(common, **lineage) for lineage in block["lineages"]]


def prepare_block(a, spec, block):
    ready = prepare(a, dict(spec, pairs=pairs(block)))
    shared = ready[0][3]
    require(
        all(torch.equal(x, shared) and _fingerprint(model.core.match) == block["matcher"] for _, model, _, x in ready),
        "Unmatched stream or matcher",
    )
    return [(p, m, parent) for p, m, parent, _ in ready], shared


def validate(block, records, spec):
    require(set(records) == set(map(str, spec["readers"])), "Missing lineage")
    same = None
    for pair in pairs(block):
        nodes = records[str(pair["reader"])]
        validate_pair(pair, nodes, spec)
        for row in nodes.values():
            require(row["matcher"] == block["matcher"], "Matcher drift")
            if same is None:
                same = row["rng"]
            require(row["rng"] == same, "Unmatched block RNG")


def train_block(a, block):
    spec = design()
    key = str(block["seed"])
    ready, x = prepare_block(a, spec, block)
    records = {}
    for pair, model, parent in ready:
        reader = str(pair["reader"])
        folder = a.out / reader / key
        folder.mkdir(parents=True)
        nodes = {}
        for arm in ARMS if pair["first"] == ARMS[0] else ARMS[::-1]:
            dest = folder / arm
            info = fit(dest, model, pair, x, spec["intervention"]["start_after"][arm])
            require(_fingerprint(parent) == pair["parent"] and _fingerprint(model) == pair["start"], "Changed start")
            nodes[arm] = info
            print(key, reader, arm, "complete", flush=True)
        validate_pair(pair, nodes, spec)
        records[reader] = nodes
    validate(block, records, spec)
    print(key, "verified six runs", flush=True)
    return records


def run(a):
    spec = design()
    for block in spec["blocks"]:
        prepare_block(a, spec, block)
    print("All starts, shared matcher weights, streams, cue rules and budgets verified", flush=True)
    a.out.mkdir(parents=True)
    save(a.out / "plan.json", spec)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
        jobs = {str(b["seed"]): pool.submit(train_block, a, b) for b in spec["blocks"]}
        records = {key: job.result() for key, job in jobs.items()}
    save(a.out / "verified.json", dict(plan_sha256=LOCK, records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "wheels", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
