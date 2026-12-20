"""Portable v4.1.8 inference snapshots. Each load starts with a fresh session."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .binding import V418
from .model import scratch
from .semantics import bind
from .study_v412 import SEEDS
from .study_v418 import reader
from .supplied import TOKENIZER

SCHEMA = "baca-v418-inference-1"


def load_bundle(path, *, device="cpu"):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    return restore_bundle(bundle, device=device)


def restore_bundle(bundle, *, device="cpu"):
    if bundle["schema"] != SCHEMA or bundle["tokenizer"] != TOKENIZER or bundle["seed"] not in SEEDS:
        raise ValueError("Wrong inference bundle")
    model = scratch("BACA", seed=bundle["seed"], gain=0.125, design=V418())
    model.load_state_dict(bundle["weights"], strict=True)
    if _fingerprint(model) != bundle["backbone"]:
        raise ValueError("Changed backbone")
    meta = bind(model, bundle["language"], "stories")
    if _fingerprint(model) != bundle["fingerprint"] or meta["inference_entries"] != bundle["entries"]:
        raise ValueError("Changed inference state")
    return model.to(device).eval()


def export(root, out, seed):
    model, stats = reader(root, "v418", seed)
    weights = model.state_dict()
    language = torch.load(out / "stories.pt", map_location="cpu", weights_only=True)
    meta = bind(model, language, "stories")
    bundle = dict(
        schema=SCHEMA,
        tokenizer=TOKENIZER,
        seed=seed,
        backbone=stats["fingerprint"],
        weights=weights,
        language=language,
        entries=meta["inference_entries"],
        fingerprint=_fingerprint(model),
    )
    path = out / str(seed) / "v418.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        torch.save(bundle, file)
    if _fingerprint(load_bundle(path)) != bundle["fingerprint"]:
        raise ValueError("Export verification failed")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    for seed in SEEDS:
        print(export(args.root, args.out, seed))
