"""Compare two start dates for v6.9 lookup training on matched full trajectories."""

import argparse
from copy import deepcopy
from math import isfinite
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v63_matcher import optimizer
from .v63_rescue import EVERY, snapshot
from .v68b_train import LAST, segment
from .v68j_train import clock, fork
from .v68k_train import locked
from .v69_train import Fade, prepare, strength

LOCK = "6637cc179b42ad999c56cdddeb52c7901b9d3441ce0c52217e15424c0bdda2a3"
PLAN = Path("reports/bi_liquid_v69b_plan.json")
ARMS = ("delayed", "early")


def design():
    return locked(PLAN, LOCK)


def schedule(start_after):
    return [strength(step, start_after) for step in range(1, LAST + 1)]


def fit(folder, initial, pair, x, start_after):
    folder.mkdir()
    model = Fade(deepcopy(initial), offset=0, start_after=start_after).cuda()
    torch.manual_seed(pair["seed"])
    opt = optimizer(model.core, "control")
    require(not opt.state and _fingerprint(model) == pair["start"], "Initial state drift")
    rng = dict(cpu=digest(torch.get_rng_state()), cuda=digest(torch.cuda.get_rng_state()))
    weights = schedule(start_after)
    hashes, losses = {}, {}

    def capture(step, loss):
        require(model.update == step, "Lookup clock drift")
        if loss is None:
            return
        require(isfinite(loss), "Nonfinite loss")
        clock(opt.state_dict(), step, len(list(model.core.parameters())))
        hashes[str(step)] = snapshot(model, folder / f"{step}.pt")
        losses[str(step)] = loss

    segment(model, opt, x.cuda(), 0, capture)
    child = fork(model, opt.state_dict())
    info = dict(
        initial=pair["start"],
        rng=rng,
        batches=digest(x),
        targets=x[:, :, 1:].numel(),
        start_after=start_after,
        schedule=digest(torch.tensor(weights)),
        child=child,
        hashes=hashes,
        losses=losses,
    )
    if "matcher" in pair:
        info["matcher"] = _fingerprint(initial.core.match)
    save(folder / "verified.json", info)
    return info


def validate(pair, nodes, spec):
    require(set(nodes) == set(ARMS), "Incomplete training pair")
    ages = {str(t) for t in range(EVERY, LAST + 1, EVERY)}
    for arm, row in nodes.items():
        offset = spec["intervention"]["start_after"][arm]
        require(
            row["start_after"] == offset
            and row["schedule"] == digest(torch.tensor(schedule(offset)))
            and row["initial"] == pair["start"]
            and row["batches"] == pair["batches"]
            and row["targets"] == spec["generator"]["targets_per_trajectory"]
            and row["hashes"].keys() == row["losses"].keys() == ages
            and row["child"]["model"] == row["hashes"][str(LAST)]
            and all(isfinite(v) for v in row["losses"].values()),
            "Training provenance drift",
        )
    a, b = (nodes[k] for k in ARMS)
    require(a["rng"] == b["rng"] and a["hashes"][str(EVERY)] != b["hashes"][str(EVERY)], "Invalid paired start")


def run(a):
    spec = design()
    ready = prepare(a, spec)
    print("Verified all initial weights, streams, rules and budgets", flush=True)
    a.out.mkdir(parents=True)
    save(a.out / "plan.json", spec)
    records = {}
    for pair, model, parent, x in ready:
        key = str(pair["seed"])
        folder = a.out / key
        folder.mkdir()
        nodes = {}
        for arm in ARMS if pair["first"] == ARMS[0] else ARMS[::-1]:
            nodes[arm] = fit(folder / arm, model, pair, x, spec["intervention"]["start_after"][arm])
            require(_fingerprint(parent) == pair["parent"] and _fingerprint(model) == pair["start"], "Changed start")
            print(key, arm, "complete", flush=True)
        validate(pair, nodes, spec)
        records[key] = nodes
        print(key, "pair verified", flush=True)
    save(a.out / "verified.json", dict(plan_sha256=LOCK, records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "wheels", "out"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
