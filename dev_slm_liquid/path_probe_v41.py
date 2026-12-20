"""Replay both sides of owner swaps without the learned copy gate at fixed weights."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .compare_v41 import SEEDS, restore
from .model import scratch
from .score_v41 import paired
from .supplied import example, load, target
from .supplied_eval import generate


@torch.inference_mode()
def without_path(model, tok, count):
    if model.training or not model.design.path_copy:
        raise ValueError("Expected frozen 4.1 path model")
    before = _fingerprint(model)
    control = scratch(seed=model.seed, gain=model.initial_gain, design=replace(model.design, path_copy=False))
    weights = {k: v for k, v in model.state_dict().items() if not k.startswith("pointer.path_gate.")}
    control.load_state_dict(weights, strict=True)
    control.to(model.cell.P.weight.device)

    def test(task, edit):
        rows = [example(i, task, "development", edit) for i in range(count)]
        pred = [v for j in range(0, count, 24) for v in generate(control, tok, rows[j : j + 24])]
        return pred, [v == target(tok, e.answer)[0] for v, e in zip(pred, rows, strict=True)]

    result = {
        task: paired(test(task, "base"), test(task, edit))
        for task, edit in (("owner", "binding"), ("item", "property"), ("compose", "binding"))
    }
    if before != _fingerprint(model):
        raise ValueError("Weights changed")
    return dict(worlds=count, fingerprint=before, without_gate=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    tok = load(args.tokenizer)
    for seed in args.seeds:
        folder = args.folder / "facts" / str(seed)
        model, _ = restore(folder / "v41.pt", "v41", seed, "cuda")
        result = without_path(model, tok, 120)
        print(seed, result, flush=True)
        with (folder / "path_off.json").open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
