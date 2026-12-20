"""Frozen depth, branch, cycle and semantic transfer screens for BACA v4.1.8."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .score_v415 import THREE_N, columns
from .score_v416 import TESTS, strict_hits
from .score_v417 import PROBES, depth_scores, transfer
from .semantics import attach
from .study_v412 import SEEDS
from .study_v418 import ARMS, reader
from .supplied import COLORS, ITEMS, PEOPLE, Example, load
from .verify_paths import direct_pairs

MODES = (*ARMS, "stories", "shuffled", "pooled_stories", "pooled_shuffled")
START = 19600


def branch(index):
    """Four links, a competing verb on the third and a property swap on the fourth."""
    rng = Random(index)
    a, b, c = rng.sample(PEOPLE, 3)
    items = rng.sample(ITEMS, 2)
    colors = rng.sample(COLORS[::2], 2)
    order = rng.sample(range(6), 6)
    for swap, flip, ask in product((0, 1), repeat=3):
        facts = [f"The {a} met the {b}.", f"The {b} called the {c}."]
        for i, verb in enumerate(("has", "saw")):
            facts.append(f"The {c} {verb} the {items[i ^ swap]}.")
        facts.extend(f"The {item} is {colors[i ^ flip]}." for i, item in enumerate(items))
        verb = ("has", "saw")[ask]
        yield Example(
            Scope(f"branch/development/{index}", "development"),
            tuple(facts[i] for i in order),
            f"The color of the item the person the person the {a} met called {verb} is",
            colors[ask ^ swap ^ flip],
        )


def cycle(index):
    """Cross three pair assignments. A fourth step can leave the requested endpoint."""
    rng = Random(index + 1000)
    people = rng.sample(PEOPLE, 6)
    order = rng.sample(range(6), 6)
    for swaps in product((0, 1), repeat=3):
        facts = []
        for j, verb in enumerate(("met", "called", "saw")):
            for i in (0, 1):
                src = people[2 * j + i]
                dst = people[(2 * (j + 1)) % 6 + (i ^ swaps[j])]
                facts.append(f"The {src} {verb} the {dst}.")
        yield Example(
            Scope(f"cycle/development/{index}", "development"),
            tuple(facts[i] for i in order),
            f"The person the person the person the {people[0]} met called saw",
            people[sum(swaps) % 2],
        )


def cases(generator):
    return list(zip(*(generator(i) for i in range(START, START + THREE_N)), strict=True))


@torch.inference_mode()
def evaluate(root, out, mode, seed, tok):
    model, stats = reader(root, mode if mode in ARMS else "v418", seed)
    result = dict(mode=mode, seed=seed, fingerprint=stats["fingerprint"], parameters=stats["parameters"])
    if mode not in ARMS:
        result["language"] = attach(model, out, mode.removeprefix("pooled_"), pooled=mode.startswith("pooled_"))
    before = _fingerprint(model)
    scores = {
        name: int(strict_hits(model, tok, cases(fn)).sum()) for name, fn in (("branch", branch), ("cycle", cycle))
    }
    print(seed, mode, scores, flush=True)
    scores.update(depth_scores(model, tok))
    for name in PROBES:
        group = columns(*TESTS[name]) if name in TESTS else columns(direct_pairs, lambda r: transfer(r, name))
        scores[name] = int(strict_hits(model, tok, group).sum())
    result["strict"] = scores
    if before != _fingerprint(model):
        raise ValueError("Weights changed during evaluation")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    tokenizer = load(args.tokenizer)
    args.out.mkdir(exist_ok=True, parents=True)
    for s in SEEDS:
        dest = args.out / f"{s}_{args.mode}.facts"
        if dest.exists():
            continue
        data = evaluate(args.root, args.out, args.mode, s, tokenizer)
        with dest.open("x", encoding="utf8") as f:
            json.dump(data, f, allow_nan=False)
        print(s, args.mode, data["strict"], flush=True)
