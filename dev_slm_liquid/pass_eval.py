"""Strict paired answers on unseen ordered chains. No scoring information enters inference."""

import argparse
from copy import copy
from dataclasses import replace
from random import Random
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .bundle_v49 import SEEDS
from .pass_train import ARMS, PHASES, folder, restore, save
from .supplied import PEOPLE, Example, load
from .v5_memory import N, battery
from .v5_reader import Reader, evaluate_policy, paired, worlds

STARTS = {"screen": 71000, "confirm": 81000}
LONG = ("five", "six")


def chain(index, depth, phase):
    if depth not in (5, 6) or phase not in PHASES:
        raise ValueError("Invalid development world")
    rng = Random(index * 10 + depth)
    a, b, c, d, e, _ = rng.sample(PEOPLE, 6)
    x, y = ("called", "helped") if phase == "screen" else ("helped", "called")
    # Same six records and predicate multiset in both prompts. The fourth and fifth cues swap.
    edges = [(a, x, b), (b, x, c), (c, x, d), (d, x, e), (d, y, a), (e, y, c if phase == "screen" else a)]
    rng.shuffle(edges)
    facts = tuple(f"The {s} {v} the {t}." for s, v, t in edges)
    graph = {(s, v): t for s, v, t in edges}
    pair = []
    for suffix in ((x, y), (y, x)):
        verbs = (x,) * 3 + suffix + (x,) * (depth - 5)
        answer = a
        for cue in verbs:
            answer = graph[answer, cue]
        prompt = "The " + "person the " * depth + a + " " + " ".join(verbs)
        pair.append(Example(Scope(f"long/development/{depth}/{index}", "development"), facts, prompt, answer))
    if pair[0].answer == pair[1].answer:
        raise ValueError("Non-discriminating probe")
    return pair


class Routed(Reader):
    """Compute more only on visible chains that exceed the four-pass default."""

    def options(self, ids, mem, mask):
        base = super().options(ids, mem, mask)
        return dict(num_loops=8 if base["num_loops"] > 4 else 4)


def extended(model):
    view = copy(model)
    view.cursor = replace(model.cursor, passes=8)
    return view


@torch.inference_mode()
def long_scores(model, tok, groups, policy):
    reader = Routed(model, "route") if policy == "route" else Reader(model, policy)
    start = perf_counter()
    passed = {k: paired(reader, tok, group) for k, group in groups.items()}
    elapsed = perf_counter() - start
    expected = 8 if policy == "route" else policy
    if dict(reader.histogram) != {expected: 4 * N}:
        raise ValueError("Wrong prompt depth on a long chain")
    return dict(passed=passed, seconds=round(elapsed, 6), passes=expected)


@torch.inference_mode()
def measure(model, tok, phase):
    start = STARTS[phase]
    before = _fingerprint(model)
    if model.training or model.cursor.passes != 4:
        raise ValueError("Frozen four-cue reader required")
    groups = worlds(start, N)
    long = {key: [chain(i, d, phase) for i in range(start, start + N)] for d, key in enumerate(LONG, 5)}
    other = extended(model)
    short = {}
    trials = {}
    for d in (4, 8) if model.seed % 2 else (8, 4):
        short[d] = evaluate_policy(model, tok, groups, d, start)
        trials[f"stock{d}"] = long_scores(model, tok, long, d)
        trials[f"wide{d}"] = long_scores(other, tok, long, d)
    trials["route"] = long_scores(other, tok, long, "route")
    if trials["route"]["passed"] != trials["wide8"]["passed"]:
        raise ValueError("Routed answers differ from forced eight")
    if before != _fingerprint(model) or model.cursor.passes != 4:
        raise ValueError("Evaluation changed reader")
    return dict(phase=phase, start=start, fingerprint=before, short=short, long=trials)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--part", choices=("memory", "answers"), required=True)
    args = p.parse_args()
    tok = load(args.tokenizer)
    for phase in PHASES:
        for seed in SEEDS:
            here = folder(args.base, phase, seed)
            for arm in ("frozen", *ARMS):
                model = restore(args.root, here, seed, arm)
                result = battery(model, tok) if args.part == "memory" else measure(model, tok, phase)
                save(here / f"{arm}.{args.part}.json", result)
                print(phase, seed, arm, args.part, flush=True)
