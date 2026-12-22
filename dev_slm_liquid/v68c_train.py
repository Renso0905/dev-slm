"""Bi-Liquid BACA v6.8C. Vary AdamW moments at fixed weights on a shared continuation."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_rescue import PIN
from .v68_receiver import END, START
from .v68b_train import NEW, SEEDS, branch, plan, prefix

ARMS = ("preserved", "cleared", "exchanged", "first_cleared")
FIRST = {"base.step.0.weight", "base.step.0.bias"}
MOMENTS = ("exp_avg", "exp_avg_sq")
PRIOR = Path("reports/bi_liquid_v68b.json")


def named_state(core, state):
    """The control optimizer uses a single parameter group in Core registration order."""
    groups = state["param_groups"]
    require(len(groups) == 1, "Unexpected optimizer groups")
    ids = groups[0]["params"]
    require(len(set(ids)) == len(ids) == len(state["state"]), "Missing optimizer state")
    values = {}
    for (name, param), index in zip(core.named_parameters(), ids, strict=True):
        item = state["state"][index]
        require(set(item) == {"step", *MOMENTS} and int(item["step"]) == START, "Unmatched AdamW step")
        require(all(item[k].shape == param.shape and item[k].dtype == param.dtype for k in MOMENTS), "Slot drift")
        values[name] = item
    require(FIRST <= values.keys(), "Missing recurrent layer")
    return values


def intervene(core, own, sibling, other, arm):
    require(arm in ARMS, "Unknown arm")
    state = deepcopy(own)
    dest, src = named_state(core, state), named_state(sibling, other)
    require(dest.keys() == src.keys(), "Different parameter names")
    for name, slot in dest.items():
        for key in MOMENTS:
            if arm == "exchanged":
                require(slot[key].shape == src[name][key].shape, "Incompatible donor")
                slot[key].copy_(src[name][key])
            elif arm == "cleared" or (arm == "first_cleared" and name in FIRST):
                slot[key].zero_()
    return state


def fingerprints(core, state):
    names = named_state(core, state)
    return {name: digest(torch.stack([item[k].detach().cpu() for k in MOMENTS])) for name, item in names.items()}


def run(a):
    pin = read(PIN)["parents"]["1701"]
    streams = plan(load(a.tokenizer), pin)
    ref = read(PRIOR)["records"]
    a.out.mkdir(parents=True, exist_ok=False)
    forks = {s: prefix(a, s, streams[s], pin) for s in SEEDS}
    window, suffix = streams[NEW][START:END], streams[NEW][END:]
    initial = {s: fingerprints(f[0].core, f[2]) for s, f in forks.items()}
    rng = forks[SEEDS[0]][3:5]
    manifest = {}
    for arm in ARMS:
        for seed, other in (SEEDS, SEEDS[::-1]):
            own, donor = forks[seed], forks[other]
            state = intervene(own[0].core, own[2], donor[0].core, donor[2], arm)
            slots = fingerprints(own[0].core, state)
            for name, value in slots.items():
                if arm == "cleared" or (arm == "first_cleared" and name in FIRST):
                    require(
                        value == digest(torch.zeros((2, *dict(own[0].core.named_parameters())[name].shape))),
                        "Moment reset drift",
                    )
                else:
                    require(value == initial[other if arm == "exchanged" else seed][name], "Moment drift")
            fork = (*own[:2], state, *rng, *own[5:])
            branch(a, pin, seed, fork, arm, window, suffix)
            key = f"{seed}.{arm}"
            manifest[key] = slots
            info = read(a.out / key / "verified.json")
            old = ref[str(seed)]["independent"]
            require(info["window"] == old["window"] and info["suffix"] == digest(suffix), "Stream drift")
            if arm == "preserved":
                for step, fp in info["hashes"].items():
                    if int(step) <= END:
                        require(fp == old["hashes"][step], "Independent replay drift")
                require(info["losses"][str(END)] == old["losses"][str(END)], "Window loss drift")
                print(seed, "verified independent replay through", END, flush=True)
    require(initial == {s: fingerprints(f[0].core, f[2]) for s, f in forks.items()}, "Fork moments changed")
    save(a.out / "moments.json", manifest)
    print("Verified eight common-stream continuations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
