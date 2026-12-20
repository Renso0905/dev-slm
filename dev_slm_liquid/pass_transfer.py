"""Fresh counterfactual records with one fixed prompt and two different correct answers."""

import argparse
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .bundle_v49 import SEEDS
from .pass_eval import extended
from .pass_train import folder, restore, save
from .supplied import PEOPLE, Example, load
from .v5_memory import N
from .v5_reader import Reader, paired

START = 91000


def counterfactual(index, depth):
    if depth not in (5, 6):
        raise ValueError("Expected five or six hops")
    rng = Random(index * 10 + depth)
    names = rng.sample(PEOPLE, 6)
    anchor = rng.choice(names)
    prompt = "The " + "person the " * depth + anchor + " called" * depth
    for _ in range(4096):
        ends = rng.sample(names, 6)
        u, v = rng.sample(range(6), 2)
        pair = []
        for _ in range(2):
            graph = dict(zip(names, ends, strict=True))
            path = [anchor]
            for _ in range(depth):
                path.append(graph[path[-1]])
            if len(set(path)) < 4 or path[-1] == path[4]:
                break
            records = tuple(f"The {k} called the {t}." for k, t in graph.items())
            pair.append(Example(Scope(f"swap/development/{depth}/{index}", "development"), records, prompt, path[-1]))
            ends[u], ends[v] = ends[v], ends[u]
        if len(pair) == 2 and pair[0].answer != pair[1].answer:
            return pair
    raise RuntimeError("No discriminating counterfactual")


@torch.inference_mode()
def transfer(model, tok):
    view = extended(model)
    groups = {d: [counterfactual(i, d) for i in range(START, START + N)] for d in (5, 6)}
    results = {}
    before = _fingerprint(model)
    for policy in (4, "route", 8) if model.seed % 2 else (8, "route", 4):
        reader = Reader(view, policy)
        tick = perf_counter()
        hits = {k: paired(reader, tok, g) for k, g in groups.items()}
        seconds = perf_counter() - tick
        expected = {5: 2 * N, 6: 2 * N} if policy == "route" else {policy: 4 * N}
        if reader.histogram != expected:
            raise ValueError("Incorrect depth")
        results[policy] = dict(passed=hits, seconds=round(seconds, 6), histogram=dict(reader.histogram))
    if _fingerprint(model) != before:
        raise ValueError("Changed snapshot")
    return dict(fingerprint=before, start=START, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--arm", choices=["frozen", "control", "variable"], required=True)
    args = p.parse_args()
    tok = load(args.tokenizer)
    for seed in SEEDS:
        here = folder(args.base, "confirm", seed)
        model = restore(args.root, here, seed, args.arm)
        result = transfer(model, tok)
        save(here / f"{args.arm}.transfer.json", result)
        print(
            seed, args.arm, [(k, sum(map(len, v["passed"].values()))) for k, v in result["results"].items()], flush=True
        )
