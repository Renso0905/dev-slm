"""Standalone v4.9 inference snapshots with whole-word coverage and ordered traversal (#60)."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .binding import V418
from .model import scratch
from .progress_v4110 import Cursor
from .relations_v419 import PredicateReader
from .semantics import StoryVectors
from .study_v4111 import SEEDS, reader
from .supplied import TOKENIZER, load

SCHEMA = "baca-v49-inference-1"
ARMS = ("v49", "ntp", "nextlat")
REGISTERS = (3, 4, 5, 6)
ENTRIES = 2_456_283
PREFIX = "cell.binding.walk."


def count(model):
    walk = model.cell.binding.walk
    neural = sum(p.numel() for p in model.parameters())
    extra = sum(b.numel() for mod in (walk.stories, walk.predicates) for b in mod.buffers())
    if neural != 2_009_665 or neural + extra != ENTRIES or ENTRIES >= 2_500_000:
        raise ValueError("Unexpected v4.9 inference budget")
    return neural + extra


def save_bundle(model, path, *, arm, parent):
    if model.training or arm not in ARMS or model.seed not in SEEDS or model.cursor != Cursor("both", REGISTERS):
        raise ValueError("Expected frozen ordered v4.9 reader")
    fp = _fingerprint(model)
    if (fp == parent) != (arm == "v49"):
        raise ValueError("Wrong parent fingerprint")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    data = dict(
        schema=SCHEMA,
        arm=arm,
        seed=model.seed,
        tokenizer=TOKENIZER,
        registers=REGISTERS,
        cursor="both",
        entries=count(model),
        fingerprint=fp,
        parent=parent,
        weights=state,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(data, f)
    return fp


def load_bundle(path, *, arm="v49", device="cpu", parent=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        arm not in ARMS
        or data["arm"] != arm
        or data["schema"] != SCHEMA
        or data["tokenizer"] != TOKENIZER
        or data["registers"] != REGISTERS
        or data["cursor"] != "both"
        or data["seed"] not in SEEDS
        or (parent is not None and data["parent"] != parent)
        or (data["parent"] == data["fingerprint"]) != (arm == "v49")
    ):
        raise ValueError("Wrong v4.9 snapshot")
    model = scratch("BACA", seed=data["seed"], gain=0.125, design=V418())
    walk = model.cell.binding.walk
    state = data["weights"]
    packed = state[PREFIX + "stories.index"]
    keys = torch.stack([(packed // 8192**p) % 8192 for p in (3, 2, 1, 0)], dim=1)
    walk.stories = StoryVectors(keys, state[PREFIX + "stories.vectors"])
    if not torch.equal(walk.stories.index, packed):
        raise ValueError("Invalid story keys")
    walk.predicates = PredicateReader(
        **{k.removeprefix(PREFIX + "predicates."): v for k, v in state.items() if k.startswith(PREFIX + "predicates.")}
    )
    model.load_state_dict(state, strict=True)
    model.cursor = Cursor("both", REGISTERS)
    if data["entries"] != count(model) or _fingerprint(model) != data["fingerprint"]:
        raise ValueError("Snapshot drift")
    return model.to(device).eval()


def export(root, out, tok):
    ref = json.loads(Path("reports/bi_liquid_v4111.json").read_text())
    if tok.reg_ids != REGISTERS:
        raise ValueError("Wrong registers")
    for seed in SEEDS:
        model, _ = reader(root, tok, seed, "coverage")
        model.cursor = Cursor("both", tok.reg_ids)
        parent = ref["runs"][f"{seed}_coverage"]["fingerprint"]
        path = out / str(seed) / "v49.pt"
        fp = save_bundle(model, path, arm="v49", parent=parent)
        restored = load_bundle(path, parent=parent)
        print(path, fp, count(restored), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    export(args.root, args.out, load(args.tokenizer))
