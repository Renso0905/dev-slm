"""Reconstruct missing control snapshots, accepting only exact rehearsal replays."""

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
from .v63_expand import PLAN
from .v63_matcher import LENGTHS, build
from .v63_rescue import EVERY, PIN, fit_stage, snapshot
from .v65_cross import HISTORY
from .v65_seed import FOCUS


def replay(a, tok, reader, seed, *, fine=False):
    pin = read(PIN)["parents"][str(reader)]
    pair = pin["paired"][str(seed)]
    archived = read(a.rescue / f"{seed}.control" / "rehearsal.json")
    final = read(HISTORY)["records"]["rehearsal"][str(seed)]["fingerprint"]
    require(archived["fingerprint"] == final, "Wrong reference")
    base, _, parent = make(a.root, a.wheels, reader, "uniform")
    require(_fingerprint(parent) == pin["parent"] and _fingerprint(base) == pin["wheel"], "Reader drift")
    model = build(parent, base.core, seed, "control")
    require(_fingerprint(model) == pair["start"], "Initial drift")
    rows = extended_stream(tok, seed, review=True, shuffle=False)
    require(len(rows) == LENGTHS["rehearsal"] and digest(rows) == pair["streams"]["rehearsal"], "Stream drift")
    folder = a.replay / str(seed)
    if fine:
        folder = folder / "fine"
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {0: snapshot(model, folder / "0.pt")}
    torch.manual_seed(seed)
    model.cuda()

    def capture(step, loss):
        previous = archived["traces"][step // EVERY - 1]
        require((step, loss) == (previous["step"], previous["loss"]), "Rehearsal loss drift")
        hashes[step] = snapshot(model, folder / f"{step}.pt")
        if step % 768 == 0:
            print(seed, step, loss, flush=True)
        return loss

    if fine:
        # The control loop calls the Core once per batch. Record completed steps before the next forward.
        completed = 0

        def record(module, args):
            nonlocal completed
            if 1344 < completed < 1440 and completed % 4 == 0:
                hashes[completed] = snapshot(model, folder / f"{completed}.pt")
            completed += 1

        hook = model.core.register_forward_pre_hook(record)
    try:
        fit_stage(model, rows.cuda(), "control", capture)
    finally:
        if fine:
            hook.remove()
    if fine:
        require(completed == len(rows), "Unexpected number of Core calls")
        original = read(folder.parent / "verified.json")
        require(all(hashes[int(k)] == v for k, v in original["hashes"].items()), "Coarse replay drift")
    require(hashes[len(rows)] == final == _fingerprint(model.cpu()), "Endpoint replay drift")
    require(_fingerprint(parent) == pin["parent"], "Reader changed")
    save(folder / "verified.json", dict(reader=reader, seed=seed, stream=digest(rows), hashes=hashes))
    print("Verified", seed, final, flush=True)


def run(a):
    tok = load(a.tokenizer)
    for reader, seed in sorted(PLAN, key=lambda p: (p[1] != FOCUS, p[1])):
        if not a.fine or seed == FOCUS:
            replay(a, tok, reader, seed, fine=a.fine)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "wheels", "rescue", "replay"):
        p.add_argument(key, type=Path)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--fine", action="store_true", help="Reconstruct the 6302 transition every four steps")
    run(p.parse_args())
