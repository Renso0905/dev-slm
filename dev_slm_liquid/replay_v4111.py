"""Check the vocabulary extension on the archived v4.1.9 panels."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .report_v419 import check
from .score_v419 import SECTIONS, evaluate
from .study_v4111 import SEEDS, reader
from .supplied import load


@torch.inference_mode()
def replay(root, tok, out, seed):
    model, entries = reader(root, tok, seed, "coverage")
    before = _fingerprint(model)
    result = dict(seed=seed, entries=entries, fingerprint=before)
    for name in SECTIONS:
        result[name] = evaluate(model, tok, name)
        check(name, result[name])
        print(seed, name, "complete", flush=True)
    if before != _fingerprint(model):
        raise ValueError("Evaluation changed weights")
    with (out / f"{seed}.replay").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    replay(args.root, load(args.tokenizer), args.out, args.seed)
