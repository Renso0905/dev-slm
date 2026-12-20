"""Extra indices for the fixed batch-32 candidates and their batch-8 control (#60)."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .joint_v49 import crossed
from .score_v49 import fork
from .score_v4110 import score
from .study_efficiency import restore
from .supplied import load

START = 42000
COUNT = 80
CANDIDATES = ("control8", "control32", "outer32")


@torch.inference_mode()
def confirm(model, tok):
    if model.training:
        raise ValueError("Expected a frozen reader")
    indices = range(START, START + COUNT)
    groups = {"fork": [list(fork(i)) for i in indices]}
    for word in ("sees", "observes"):
        groups[word] = [list(crossed(i, word, 3)) for i in indices]
    before = _fingerprint(model)
    passed = {k: score(model, tok, group)["passed"] for k, group in groups.items()}
    if before != _fingerprint(model):
        raise ValueError("Changed reader")
    return dict(fingerprint=before, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "initial", "selective", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        rows = {}
        for name in CANDIDATES:
            folder = args.selective if name == "outer32" else args.initial
            model = restore(args.root, folder / str(seed), seed, name)
            rows[name] = confirm(model, tok)
            print(seed, name, {k: len(v) for k, v in rows[name]["passed"].items()}, flush=True)
        with (args.out / f"confirm_{seed}.json").open("x") as f:
            json.dump(dict(start=START, count=COUNT, seed=seed, runs=rows), f)
