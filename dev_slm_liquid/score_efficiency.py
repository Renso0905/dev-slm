"""Frozen free-response checks for efficiency research, with and without external records (#60)."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .joint_v49 import FORMS, START, crossed
from .score_v49 import START as FORK_START
from .score_v49 import fork
from .score_v414 import memory
from .score_v4110 import WORLDS, multiword, score
from .study_efficiency import ARMS, parent, restore
from .supplied import load, target
from .supplied_eval import cases, generate

N = 40


@torch.inference_mode()
def probes(model, tok):
    if model.training or model.embedder.emb.weight.device.type != "cpu":
        raise ValueError("Expected frozen CPU reader")
    before = _fingerprint(model)
    panels = {"fork": [list(fork(i)) for i in range(FORK_START, FORK_START + WORLDS)]}
    for form in FORMS:
        panels[form] = [list(crossed(i, form, 3)) for i in range(START, START + WORLDS)]
    result = {}
    for key, groups in panels.items():
        scores = score(model, tok, groups)
        result[key] = scores["worlds"]["strict"]
    result["multiword"] = multiword(model, tok)["strict"]
    for kind in ("base", "no_evidence", "missing_owner", "missing_item", "new_owner_lookup"):
        rows = cases(kind, N)
        tokens = generate(model, tok, rows, fork_b=kind != "no_evidence")
        result[kind] = sum(t == target(tok, row.answer)[0] for t, row in zip(tokens, rows, strict=True))
    retention = memory(model, tok, n=N)
    result.update(revision=retention["revise_and_keep"], retention=retention["both"]["retention"])
    if before != _fingerprint(model):
        raise ValueError("Evaluation changed the reader")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--arms", choices=["v49", *ARMS], nargs="+", default=["v49", *ARMS])
    args = parser.parse_args()
    tok = load(args.tokenizer)
    for seed in args.seeds:
        folder = args.out / str(seed)
        for name in args.arms:
            model = parent(args.root, seed)[0] if name == "v49" else restore(args.root, folder, seed, name)
            result = probes(model, tok)
            with (folder / f"{name}.probes.json").open("x") as f:
                json.dump(dict(fingerprint=_fingerprint(model), correct=result), f)
            print(seed, name, result, flush=True)


if __name__ == "__main__":
    main()
