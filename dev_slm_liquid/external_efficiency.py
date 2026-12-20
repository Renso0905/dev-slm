"""Paired record changes on fresh development indices. No learning or stored prompt state (#60)."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .study_efficiency import parent, restore
from .supplied import example, load, target
from .supplied_eval import generate

START = 41000
COUNT = 40


def pair(index):
    return tuple(example(index, "compose", "development", edit) for edit in ("base", "binding"))


@torch.inference_mode()
def compare(model, tok):
    before = _fingerprint(model)
    first, second = zip(*(pair(i) for i in range(START, START + COUNT)), strict=True)
    if any(a.prompt != b.prompt or a.answer == b.answer for a, b in zip(first, second, strict=True)):
        raise ValueError("Expected the same question with different evidence and answers")
    a = generate(model, tok, first)
    b = generate(model, tok, second)
    without = generate(model, tok, first, fork_b=False)
    left = [target(tok, row.answer)[0] for row in first]
    right = [target(tok, row.answer)[0] for row in second]
    if before != _fingerprint(model):
        raise ValueError("Changed reader")
    return dict(
        fingerprint=before,
        both=sum(x == original and y == edited for x, y, original, edited in zip(a, b, left, right, strict=True)),
        without=sum(x == original for x, original in zip(without, left, strict=True)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "initial", "selective", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    report = dict(start=START, worlds=COUNT, runs=[])
    for seed in SEEDS:
        for name in ("v49", "control8", "control32", "ff32", "outer32"):
            out = args.selective if name in ("ff32", "outer32") else args.initial
            model = parent(args.root, seed)[0] if name == "v49" else restore(args.root, out / str(seed), seed, name)
            row = dict(seed=seed, arm=name, **compare(model, tok))
            report["runs"].append(row)
            print(row, flush=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
