"""Check an installed guard on legacy supplied evidence and mixed short/long traffic."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS, count
from .pass_eval import STARTS
from .pass_guard import bank_mode, build, install
from .pass_route import check
from .pass_train import PHASES, folder, restore, save
from .supplied import load
from .v5_memory import N
from .v5_reader import evaluate_policy, worlds


def guarded(root, here, seed, arm):
    model = restore(root, here, seed, arm)
    info = json.loads((here / f"{arm}.guard.json").read_text())
    if _fingerprint(model) != info["fingerprint"]:
        raise ValueError("Unexpected training state")
    file = here / f"{arm}.correction.pt"
    if not file.exists():
        checkpoint = torch.load(root / str(seed) / "v49.pt", map_location="cpu", weights_only=True, mmap=True)
        parts = build(model, checkpoint["weights"])
        del checkpoint
        with file.open("xb") as f:
            torch.save(parts, f)
        del parts
    install(model, torch.load(file, map_location="cpu", weights_only=True), count(model))
    if _fingerprint(model) != info["guard"]:
        raise ValueError("Incorrect compressed weights")
    return model


@torch.inference_mode()
def session(root, here, seed, phase, arm, tok):
    model = guarded(root, here, seed, arm)
    record = json.loads((here / f"{arm}.answers.json").read_text())
    start = STARTS[phase]
    with bank_mode(model):
        short = evaluate_policy(model, tok, worlds(start, N), 4, start)
    record["short"]["4"] = short
    record["fingerprint"] = _fingerprint(model)
    mixed = check(model, tok, phase, record)
    # Matched warm single-thread bank read kernel, no observation construction or tokenization.
    from copy import copy

    view = copy(model)
    view.frozen_h = model.cell.initial_state()[None, None]
    ids = torch.tensor([[*tok.encode("The red button"), *tok.reg_ids]])
    samples = {"ordinary": [], "guarded": []}
    for i in range(8):
        for name in ("ordinary", "guarded") if i % 2 else ("guarded", "ordinary"):
            begin = perf_counter()
            if name == "guarded":
                with bank_mode(view):
                    view.forward_hidden(ids, num_loops=4)
            else:
                view.forward_hidden(ids, num_loops=4)
            if i >= 2:
                samples[name].append(perf_counter() - begin)
    return dict(
        fingerprint=_fingerprint(model),
        short=short,
        mixed=mixed,
        read_ms={k: round(1000 * median(v), 4) for k, v in samples.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--arm", choices=["control", "variable"], required=True)
    args = p.parse_args()
    tok = load(args.tokenizer)
    for phase in PHASES:
        for seed in SEEDS:
            here = folder(args.base, phase, seed)
            result = session(args.root, here, seed, phase, args.arm, tok)
            save(here / f"{args.arm}.session.json", result)
            print(phase, seed, args.arm, result["read_ms"], flush=True)
