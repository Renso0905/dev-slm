"""Independently replay the post-hoc 6301 fork-960 finding without restoring an optimizer."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_attention import make
from .context_play import extended_stream
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_matcher import build
from .v63_rescue import PIN, fit_stage, snapshot
from .v68b_train import LAST, NEW

SEED, FORK = 6301, 960
LEFT, RIGHT = 1632, 1728


def run(a):
    reference = read(a.out / f"{SEED}.{FORK}" / "verified.json")
    original = read(a.replay / str(SEED) / "verified.json")["hashes"]
    pin = read(PIN)["parents"]["1701"]
    tok = load(a.tokenizer)
    base, _, parent = make(a.root, a.wheels, 1701, "uniform")
    require(_fingerprint(parent) == pin["parent"] and _fingerprint(base) == pin["wheel"], "Parent drift")
    model = build(parent, base.core, SEED, "control")
    require(_fingerprint(model) == original["0"], "Start drift")
    data = extended_stream(tok, SEED, review=True, shuffle=False)
    data[FORK:] = extended_stream(tok, NEW, review=True, shuffle=False)[FORK:]
    require(digest(data[:FORK]) == reference["prefix"] and digest(data[FORK:]) == reference["suffix"], "Stream drift")
    folder = a.out / "confirm"
    folder.mkdir(exist_ok=False)
    hashes = {}
    torch.manual_seed(SEED)
    model.cuda()
    completed = 0

    def record(module, args):
        nonlocal completed
        if LEFT < completed < RIGHT and completed % 4 == 0:
            hashes[completed] = snapshot(model, folder / f"{completed}.pt")
        completed += 1

    def capture(step, loss):
        key = str(step)
        fp = snapshot(model, folder / f"{step}.pt")
        require(fp == (original if step < FORK else reference["hashes"])[key], "Uninterrupted replay drift")
        if step > FORK:
            require(loss == reference["losses"][key], "Uninterrupted loss drift")
        hashes[step] = fp
        return loss

    handle = model.core.register_forward_pre_hook(record)
    try:
        fit_stage(model, data.cuda(), "control", capture)
    finally:
        handle.remove()
    require(completed == LAST and _fingerprint(parent) == pin["parent"], "Incomplete replay")
    save(folder / "verified.json", dict(stream=digest(data), hashes=hashes))
    print("Matched all common fingerprints and post-switch loss blocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
