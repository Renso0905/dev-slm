"""Paired lexical transfer. No changes to the query progress or decoder."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .score_v419 import COUNT, panel
from .study_v4111 import ARMS, SEEDS, reader
from .supplied import load, target
from .supplied_eval import generate

CANONICAL = ("has", "saw")
PAIRS = {
    "own": ("owns", "noticed"),
    "keep": ("keeps", "watched"),
    "hold": ("holds", "observed"),
    "present": ("held", "observes"),
    "carry": ("carried", "spotted"),
    "possess": ("possessed", "viewed"),
    "grasp": ("grasped", "glimpsed"),
}
START = 29100


def reword(row):
    _, who, verb, _ = row.prompt.split()
    return replace(row, prompt=f"The thing the {who} {verb} is")


def cases(name, reverse, novel):
    records, query = CANONICAL, PAIRS[name]
    if reverse:
        records, query = query, records
    for col in panel("direct", records, query, start=START):
        yield [reword(r) for r in col] if novel else col


@torch.inference_mode()
def evaluate(model, tok):
    scores = {}
    for frame in ("direct", "thing"):
        for direction in ("forward", "reverse"):
            for name in PAIRS:
                hits = []
                for col in cases(name, direction == "reverse", frame == "thing"):
                    predicted = generate(model, tok, col)
                    hits.append([y == target(tok, r.answer)[0] for y, r in zip(predicted, col, strict=True)])
                h = torch.tensor(hits)
                scores[f"{frame}/{direction}/{name}"] = dict(
                    strict=int(h.all(0).sum()), individual=h.view(2, 2, COUNT).sum((0, 2)).tolist()
                )
    for name, records, query in [
        ("literal", CANONICAL, CANONICAL),
        ("unrelated", CANONICAL, ("sleeps", "smiled")),
        ("absent", ("met", "called"), CANONICAL),
    ]:
        hits = []
        for col in panel("direct", records, query, start=START + COUNT):
            expected = [target(tok, r.answer if name == "literal" else "?")[0] for r in col]
            hits.append([a == b for a, b in zip(generate(model, tok, col), expected, strict=True)])
        scores[name] = dict(strict=int(torch.tensor(hits).all(0).sum()), responses=int(torch.tensor(hits).sum()))
    return scores


def run(root, tok, out, seed):
    runs = {}
    stream = initial = None
    for arm in ARMS:
        training = weights = None
        if arm in ("context", "verb"):
            saved = torch.load(out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True)
            if (saved["seed"], saved["arm"]) != (seed, arm):
                raise ValueError("Mismatched checkpoint")
            weights, training = saved["weights"], saved["training"]
            if stream is not None and (saved["stream"], training["initial"]) != (stream, initial):
                raise ValueError("Unmatched stream or initialization")
            stream, initial = saved["stream"], training["initial"]
        model, entries = reader(root, tok, seed, arm, weights)
        if training and _fingerprint(model.cell.binding.walk.predicates.scorer) != training["final"]:
            raise ValueError("Scorer drift")
        fingerprint = _fingerprint(model)
        scores = evaluate(model, tok)
        if _fingerprint(model) != fingerprint:
            raise ValueError("Evaluation changed model state")
        runs[arm] = dict(entries=entries, fingerprint=fingerprint, training=training, scores=scores)
        print(seed, arm, entries, sum(v["strict"] for k, v in scores.items() if "/" in k), flush=True)
    with (out / f"{seed}.json").open("x") as f:
        json.dump(dict(seed=seed, stream=stream, runs=runs), f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    run(args.root, load(args.tokenizer), args.out, args.seed)
