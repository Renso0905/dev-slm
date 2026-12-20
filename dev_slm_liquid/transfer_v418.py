"""Post-hoc check for verb-tense and default-branch shortcuts in the story experiment."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .score_v416 import strict_hits
from .semantics import attach
from .study_v412 import SEEDS
from .study_v418 import reader
from .supplied import load
from .verify_paths import direct_pairs

START = 20500
COUNT = 24
PAIRS = (
    ("owns", "noticed"),
    ("keeps", "watched"),
    ("holds", "observed"),
    ("owned", "sees"),
    ("kept", "watches"),
    ("possesses", "spotted"),
    ("runs", "walked"),
    ("sleeps", "smiled"),
)
MODES = ("v418", "pooled_stories", "pooled_shuffled")


def prompts(pair):
    mapping = dict(zip(("has", "saw"), pair, strict=True))
    groups = zip(*(direct_pairs(i) for i in range(START, START + COUNT)), strict=True)
    return [[replace(r, prompt=" ".join(mapping.get(w, w) for w in r.prompt.split())) for r in col] for col in groups]


@torch.inference_mode()
def screen(root, out, mode, s, tok):
    model, stats = reader(root, "v418", s)
    language = None
    if mode != "v418":
        language = attach(model, out, mode.removeprefix("pooled_"))
    before = _fingerprint(model)
    results = {" ".join(pair): int(strict_hits(model, tok, prompts(pair)).sum()) for pair in PAIRS}
    if before != _fingerprint(model):
        raise ValueError("Changed evaluation weights")
    return dict(seed=s, mode=mode, fingerprint=stats["fingerprint"], language=language, strict=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=MODES)
    args = p.parse_args()
    tok = load(args.tokenizer)
    for seed in SEEDS:
        dest = args.out / f"{seed}_{args.mode}.lexical"
        if dest.exists():
            continue
        result = screen(args.root, args.out, args.mode, seed, tok)
        print(seed, args.mode, result["strict"], flush=True)
        with dest.open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False)
