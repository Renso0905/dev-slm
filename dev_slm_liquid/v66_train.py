"""Reproduce the first 384 updates of the six pinned remapping continuations."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_memory import Sessions
from .balance_report import LIVE
from .context_fit import fit
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import UPDATES, stories, streams
from .v63_expand import PLAN, controls, expand, restore
from .v64_curriculum import curriculum, pools
from .v64_train import PIN_64, label
from .v65_cross import HISTORY

SHORT = (96, 192, 288, 384)
PRIMARY = 192
GAIN = 0.25


def train(a, tok, text, source, pin):
    seed, reader = source["seed"], source["parent"]
    small = restore(a.root, a.rescue, source)
    rows = streams(tok, seed, text)["mixed"]
    system, schedule, info = expand(small, seed, rows)
    variants, stats = curriculum(tok, rows, seed, *pools(tok, text))
    batch = variants["remap"]
    archived = read(a.trials / f"{label(seed, 'remap')}.json")
    info.update(stream=digest(batch), curriculum="remap")
    require(
        pin["seed"] == seed
        and pin["stats"] == stats
        and len(batch) == len(schedule) == UPDATES
        and all(pin["arms"]["remap"][k] == v == archived[k] for k, v in info.items()),
        "Remap stream or start drift",
    )
    final = read(HISTORY)["records"]["remap"][str(seed)]["fingerprint"]
    require(archived["fingerprint"] == final, "Unmatched full continuation")
    folder = a.out / str(seed)
    folder.mkdir()
    live = Sessions(system.memory, tok)
    require(live.measure() == LIVE, "Memory drift")
    torch.manual_seed(reader + 6001)
    model = system.neural.cuda()
    hashes = {}

    def capture(step):
        with (folder / f"{step}.pt").open("xb") as out:
            torch.save(model.adapted().state_dict(), out)
        hashes[step] = _fingerprint(model)
        print(seed, step, hashes[step][:12], flush=True)

    def depth(step):
        if step in SHORT:
            capture(step)
        return schedule[step]

    stop = SHORT[-1]
    summary = fit(
        model,
        batch[:stop].cuda(),
        steps=stop,
        schedule_steps=UPDATES,
        midpoint=live.revise,
        trainable=model.adapted().parameters(),
        step_depth=depth,
    )
    capture(stop)
    model.cpu()
    require(
        live.revised and live.measure() == LIVE and system.metadata()["parent"] == archived["parent"],
        "Protected reader drift",
    )
    require(
        tuple(hashes) == SHORT and summary["loss_by_64"] == archived["loss_by_64"][: stop // 64], "Prefix loss drift"
    )
    hashes[UPDATES] = final
    save(folder / "verified.json", dict(reader=reader, seed=seed, hashes=hashes, plan=info, loss=summary["loss_by_64"]))
    print(seed, "verified", summary["seconds"], "seconds", flush=True)


def run(a):
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    sources = controls(a.rescue)
    pins = read(PIN_64)["seeds"]
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "plan.json", dict(steps=[*SHORT, UPDATES], primary=PRIMARY, gain=GAIN, seeds=PLAN))
    for (reader, seed), source, pin in zip(PLAN, sources, pins, strict=True):
        require((source["parent"], source["seed"]) == (reader, seed), "Wrong seed")
        train(a, tok, text, source, pin)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "rescue", "trials", "out"):
        p.add_argument(key, type=Path)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
