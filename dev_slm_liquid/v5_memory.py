"""Frozen CPU memory battery for every candidate. Evidence-free liquid reads keep four passes."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .score_v414 import capacity, memory
from .study_v418 import stress
from .supplied import load
from .v5_methods import RECIPES
from .v5_train import parent, restore

N = 24


@torch.inference_mode()
def battery(model, tok):
    fp = _fingerprint(model)
    result = memory(model, tok, n=N)
    full = capacity(model, tok)
    checks = dict(
        revision=result["revise_and_keep"],
        retention=result["both"]["retention"],
        separation=result["both_panels"],
        immediate=result["both"]["immediate"],
        old_and_new=result["old_and_new"],
        identical=result["identical"],
        routed=result["routed"],
        capacity=full["full"],
        survivor=full["survivor"],
        new=full["new"],
        **stress(model, tok, n=N),
    )
    if fp != _fingerprint(model):
        raise ValueError("Memory probes changed model")
    return dict(fingerprint=fp, checks=checks)


def source(root, out, seed, name):
    if name == "frozen":
        return parent(root, seed)[0]
    return restore(root, out / str(seed), name, seed)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--arms", nargs="+", choices=["frozen", *RECIPES], default=["frozen", *RECIPES])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    return p


def save(folder, name, part, record):
    with (folder / f"{name}.{part}.json").open("x") as f:
        json.dump(record, f, allow_nan=False)


if __name__ == "__main__":
    args = parser().parse_args()
    tok = load(args.tokenizer)
    for seed in args.seeds:
        for name in args.arms:
            record = battery(source(args.root, args.out, seed, name), tok)
            save(args.out / str(seed), name, "memory", record)
            print(seed, name, record, flush=True)
