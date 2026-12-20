"""Replay original development panels on the opt-in reader and compare by seed."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .progress_v4110 import load_bundle
from .report_v419 import check
from .score_v419 import SECTIONS, evaluate
from .study_v412 import SEEDS
from .supplied import load


def load_reference(root, tok, seed, arm):
    archive = json.loads(Path("reports/bi_liquid_v419.json").read_text())
    row = archive["runs"][f"{seed}_v419"]
    model = load_bundle(root / str(seed) / "v419.pt", tok, arm=arm)
    walk = model.cell.binding.walk
    entries = sum(p.numel() for p in model.parameters())
    entries += sum(t.numel() for module in (walk.stories, walk.predicates) for t in module.buffers())
    if model.seed != seed or _fingerprint(model) != row["fingerprint"] or entries != archive["entries"]["v419"]:
        raise ValueError("Wrong reference weights or entry count")
    return model, row


@torch.inference_mode()
def replay(root, tok, seed, out, sections):
    model, row = load_reference(root, tok, seed, "both")
    out.mkdir(exist_ok=True, parents=True)
    for name in sections:
        path = out / f"{seed}.{name}"
        if path.exists():
            raise FileExistsError(path)
        result = evaluate(model, tok, name)
        check(name, result)
        if _fingerprint(model) != row["fingerprint"]:
            raise ValueError("Changed inference state")
        print(seed, name, "matches reference", row[name] == result, flush=True)
        with path.open("x") as f:
            json.dump(dict(seed=seed, fingerprint=row["fingerprint"], section=name, scores=result), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--sections", nargs="+", default=SECTIONS, choices=SECTIONS)
    args = p.parse_args()
    replay(args.root, load(args.tokenizer), args.seed, args.out, args.sections)
