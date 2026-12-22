"""Cross learned weights and carried AdamW moments on every v6.8J continuation."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_rescue import PIN
from .v68c_train import MOMENTS
from .v68f_train import JOIN, reconstruct
from .v68j_train import branch, codes, fork, preflight, trajectory
from .v68j_train import plan as j_plan

LOCK = "ddc19e9fb3d4356911331bf97654e58ba030a29a79fb33a328e609d0514bba5b"
PLAN = Path("reports/bi_liquid_v68k_plan.json")


def locked(path, expected):
    value = read(path)
    require(sha256(json.dumps(value, sort_keys=True).encode()).hexdigest() == expected, "Archive or plan drift")
    return value


def design():
    spec = locked(PLAN, LOCK)
    old = j_plan()
    replay = locked(Path("reports/bi_liquid_v68j_replay.json"), spec["v68j"]["replay"])
    require(replay["plan_sha256"] == spec["v68j"]["plan"], "Wrong replay")
    return spec, old, replay


def cross(weights, donor, age):
    """branch() deep-copies both sources and verifies the composite fingerprint after loading."""
    model, own, rng, fp = weights
    other, opt, other_rng, ref = donor
    require(all(torch.equal(a, b) for a, b in zip(rng, other_rng, strict=True)), "Unmatched RNG")
    dest, src = model.state_dict(), other.state_dict()
    require(
        dest.keys() == src.keys() and all(torch.equal(dest[k], src[k]) for k in dest if not k.startswith("core.")),
        "Non-Core drift",
    )
    require(own["param_groups"] == opt["param_groups"] and len(opt["param_groups"]) == 1, "Group drift")
    names = list(model.core.named_parameters())
    require([k for k, _ in names] == [k for k, _ in other.core.named_parameters()], "Parameter order drift")
    ids = list(range(len(names)))
    require(ids == opt["param_groups"][0]["params"] == list(opt["state"]) == list(own["state"]), "Slot order drift")
    for i, (_, p) in enumerate(names):
        for state in (own, opt):
            slot = state["state"][i]
            require(set(slot) == {"step", *MOMENTS} and slot["step"].item() == age, "AdamW clock or slot drift")
            require(all(slot[k].shape == p.shape and slot[k].dtype == p.dtype for k in MOMENTS), "Slot shape drift")
    return model, opt, rng, dict(fp, moments=ref["moments"])


def validate(nodes, old):
    require(set(nodes) == {k for width in (1, 4, 5) for k in codes(width)}, "Incomplete paths")
    for key, row in nodes.items():
        w = key[0]
        if len(key) == 1 or w == key[1]:
            require(row == old[w + key[2:]], "Intact control drift")
            continue
        ref = old[w + key[2:]]
        parent = (
            dict(old[w]["child"], moments=old[key[1]]["child"]["moments"])
            if len(key) == 4
            else nodes[key[:-1]]["child"]
        )
        require(
            row["parent"] == parent
            and all(row[k] == ref[k] for k in ("batches", "start", "end"))
            and row["hashes"].keys() == ref["hashes"].keys() == row["losses"].keys()
            and row["child"]["model"] == row["hashes"][str(row["end"])]
            and all(isfinite(loss) for loss in row["losses"].values()),
            "Hybrid drift",
        )


def replay_pair(folder, root, prefix, xs, pair, old):
    folder.mkdir()
    a, b = pair["start"], pair["end"]
    entries, nodes = {}, {}
    for w in codes(1):
        entries[w], nodes[w] = branch(folder / w, root, xs[int(w)][JOIN:a], JOIN, old[w])
        require(nodes[w] == old[w], "Entry drift")
        print(folder.name, w, "verified entry", a, flush=True)
    for wm in codes(2):
        w, m = wm
        source = cross(entries[w], entries[m], a)
        for nr in codes(2):
            key = wm + nr
            window = trajectory(prefix, xs, pair, w + nr + "0")[a:b]
            mid, nodes[key] = branch(folder / key, source, window, a, old[w + nr] if w == m else None)
            for f in codes(1):
                path = key + f
                _, nodes[path] = branch(folder / path, mid, xs[int(f)][b:], b, old[w + nr + f] if w == m else None)
                print(folder.name, path, "complete", flush=True)
    validate(nodes, old)
    return nodes


def run(a):
    spec, old, replay = design()
    pin = read(PIN)["parents"]["1701"]
    prefix, source, data = preflight(a.tokenizer, old, pin)
    print("Verified J batches and budgets for all WM combinations", flush=True)
    a.out.mkdir(parents=True)
    save(a.out / "plan.json", spec)
    model, state, parent = reconstruct(a, pin, prefix, source)
    torch.manual_seed(old["seed"])
    origin = fork(model, state)
    require(origin == replay["origin"], "Common fork drift")
    root = (model, state, (torch.get_rng_state(), torch.cuda.get_rng_state()), origin)
    trees = {}
    for name, pair in old["pairs"].items():
        trees[name] = replay_pair(a.out / name, root, prefix, data[name], pair, replay["trees"][name])
        require(_fingerprint(parent) == pin["parent"], "Reader drift")
        print(name, "verified 16 intact and 16 hybrid paths", flush=True)
    save(a.out / "verified.json", dict(plan_sha256=LOCK, origin=origin, trees=trees))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
