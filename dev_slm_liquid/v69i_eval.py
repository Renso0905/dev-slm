"""Verify the whole rehearsal and evaluate all prescribed checkpoints under H's rules."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v68_receiver import checkpoint
from .v69h_eval import evaluate
from .v69i_inputs import questions
from .v69i_train import LOCK, design, validate


def cohort(spec, meta):
    require(meta["plan_sha256"] == LOCK, "Training plan mismatch")
    records = meta["records"]
    validate(spec, records)
    selected = {
        str(p["seed"]): {str(age): records[str(p["seed"])]["hashes"][str(age)] for age in spec["ages"]}
        for p in spec["pairs"]
    }
    return dict(spec, models=selected)


def load_all(a, spec, meta):
    source = next(row for row in controls(a.rescue) if row["parent"] == spec["reader"])
    small = restore(a.root, a.rescue, source)
    models = {}
    for key, ages in spec["models"].items():
        folder = a.out / key / spec["schedule"]
        record = meta["records"][key]
        require(read(folder / "verified.json") == record, "Training record mismatch")
        for age, fp in record["hashes"].items():
            if age in ages:
                require(fp == ages[age], "Wrong late snapshot")
                model = deepcopy(checkpoint(small, folder, int(age))).cuda().requires_grad_(False)
                models[key, age] = model, _fingerprint(model)
            else:
                state = torch.load(folder / f"{age}.pt", map_location="cpu", weights_only=True)
                small.neural.core.load_state_dict(state, strict=True)
                require(small.metadata()["fingerprint"] == fp, "Snapshot drift")
    require(len(models) == 24, "Missing checkpoints")
    return models


def run(a):
    original = design()
    require(not a.report.exists() and read(a.out / "plan.json") == original, "Wrong run or output")
    meta = read(a.out / "verified.json")
    spec = cohort(original, meta)
    inputs, y, hashes = questions(a, spec)
    require(hashes == spec["panel"], "Panel drift")
    models = load_all(a, spec, meta)
    print("Verified all 288 training snapshots and 48,000 questions", flush=True)
    records, result = evaluate(spec, models, inputs, y)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, models=spec["models"], records=records, decisions=result))
    print("Replication", result["passed"]["reliable"], len(result["passes"]["joint"]["reliable"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "rescue", "cache", "out", "report"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
