"""Separate intermediate-update audit on the confirmation seed with the largest bank losses."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import count
from .pass_guard import bank_mode, build, cost, install
from .pass_train import data, folder, parent, save, train
from .supplied import load
from .v5_memory import battery

STAGES = (16, 32, 48, 64)
SEED = 1701


def capture(root, here, arm, rows):
    model, _ = parent(root, SEED)

    def checkpoint(step, reader):
        if step in STAGES:
            with (here / f"{arm}.{step}.pt").open("xb") as f:
                torch.save({k: p.detach().cpu() for k, p in reader.named_parameters()}, f)

    train(model.cuda(), rows.cuda(), arm, checkpoint)


@torch.no_grad()
def audit(root, here, arm, step, tok):
    model, _ = parent(root, SEED)
    weights = torch.load(here / f"{arm}.{step}.pt", weights_only=True, map_location="cpu")
    if weights.keys() != dict(model.named_parameters()).keys():
        raise ValueError("Incorrect trainable weights")
    model.load_state_dict({**model.state_dict(), **weights})
    del weights
    mark = _fingerprint(model)
    start = perf_counter()
    plain = battery(model, tok)["checks"]
    elapsed = perf_counter() - start
    source = torch.load(root / str(SEED) / "v49.pt", map_location="cpu", weights_only=True, mmap=True)
    parts = build(model, source["weights"])
    del source
    entries = count(model)
    install(model, parts, entries)
    start = perf_counter()
    with bank_mode(model):
        guarded = battery(model, tok)["checks"]
    return dict(
        fingerprint=mark,
        step=step,
        seed=SEED,
        arm=arm,
        plain=plain,
        guarded=guarded,
        entries=entries + cost(parts),
        plain_seconds=round(elapsed, 4),
        guarded_seconds=round(perf_counter() - start, 4),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--arm", choices=["control", "variable"], required=True)
    p.add_argument("--steps", type=int, nargs="+", choices=STAGES, default=STAGES)
    args = p.parse_args()
    tok = load(args.tokenizer)
    here = folder(args.base, "confirm", SEED)
    if args.capture:
        capture(args.root, here, args.arm, data(tok, args.cache, "confirm")[0])
    else:
        for step in args.steps:
            row = audit(args.root, here, args.arm, step, tok)
            save(here / f"{args.arm}.{step}.audit.json", row)
            print(args.arm, step, row["plain"]["capacity"], row["guarded"]["capacity"], flush=True)
