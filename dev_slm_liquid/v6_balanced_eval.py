"""Reload and evaluate balanced v6 bundles on the original v6 panels."""

import json

import torch

from .balance_report import LIVE
from .context_report import METRICS
from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v5_report import read, valid_positive
from .v6_balanced_train import REFERENCE, check_active, initialize
from .v6_eval import measure
from .v6_probe import battery_rows
from .v6_report import summarize, validate_row
from .v6_train import POSITIONS, UPDATES, args, stories, streams


def evaluate(a, tok, seed, arm, raw, held, prepared):
    initial, provenance = initialize(a, seed, arm, raw)
    name = f"{seed}.6M.{arm}"
    system, fit = restore(a, seed, name, initial, provenance)
    row = measure(name, system, tok, held, prepared)
    validate_row(row)
    return {**fit, **row}


def restore(a, seed, name, initial, provenance):
    system = type(initial).load(a.out / f"{name}.pt")
    check_active(system.neural)
    meta = system.metadata()
    fit = read(a.out / f"{name}.json")
    require(meta["parent"] == initial.metadata()["parent"] and meta["seed"] == seed, "Wrong reader")
    require(meta["fingerprint"] != provenance["start"], "Untrained bundle")
    require(all(fit[k] == v for k, v in {**meta, **provenance}.items()), "Wrong continuation")
    require(fit["before"] == fit["after"] == LIVE, "Failed memory checks")
    require(len(fit["loss_by_64"]) * 64 == UPDATES, "Wrong update count")
    valid_positive(fit["seconds"], fit["peak_bytes"], *fit["loss_by_64"])
    return system, fit


def report(a):
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache)
    old = read(REFERENCE)
    require(digest(text) == old["story_pool"] and {k: digest(v) for k, v in held.items()} == old["held"], "Split drift")
    prepared = {
        k: (rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda"))
        for k, rows in battery_rows(tok).items()
    }
    seeds = {}
    require(len(set(a.seeds)) == len(a.seeds) and len(set(a.arms)) == len(a.arms), "Duplicate run")
    for seed in a.seeds:
        raw = streams(tok, seed, text)
        arms = {arm: evaluate(a, tok, seed, arm, raw[arm], held, prepared) for arm in a.arms}
        seeds[seed] = dict(arms=arms)
    return dict(
        version="v6-balanced-6M",
        metrics=METRICS,
        positions=POSITIONS,
        updates=UPDATES,
        story_pool=digest(text),
        held=old["held"],
        results={arm: summarize(seeds.values(), arm) for arm in a.arms},
        seeds=seeds,
    )


if __name__ == "__main__":
    a = args(report=True)
    record = report(a)
    with a.dest.open("x") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
    print(record["results"])
