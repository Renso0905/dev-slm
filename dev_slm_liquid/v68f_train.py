"""Bi-Liquid BACA v6.8F. Rebuild the 680503 switch-672 state and branch at 1,152."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_attention import make
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_matcher import build, optimizer
from .v63_rescue import EVERY, PIN, snapshot
from .v68b_train import LAST, NEW, segment
from .v68d_train import TARGETS, prepare_state
from .v68e_train import FRESH, REFERENCE, SEED, generate

SOURCE = 680503
JOIN = 1152
COLUMNS = (NEW, *FRESH)
RUNS = tuple(s for s in COLUMNS if s != SOURCE)
HISTORIES = ("1152", "960", "672")
PREVIOUS = Path("reports/bi_liquid_v68e.json")


def trajectory(streams, history, tail):
    require(history in HISTORIES and tail in COLUMNS, "Unknown history or tail")
    data = streams[tail].clone()
    n = int(history)
    data[:n] = streams[SEED][:n]
    if n < JOIN:
        data[n:JOIN] = streams[SOURCE if n == 672 else NEW][n:JOIN]
    return data


def archived(streams):
    d, e = read(REFERENCE), read(PREVIOUS)
    require(all(d[k] == e[k] for k in ("prompts", "labels", "reassigned")), "Panel drift")
    old = d["records"][str(SEED)]
    rows = {}
    for history in HISTORIES:
        entries = {}
        for tail in COLUMNS:
            if history == "672" and tail != SOURCE:
                continue
            arm = "block" if history == "960" else history
            entry = old[history] if tail == NEW else e["records"][str(tail)][arm]
            data = trajectory(streams, history, tail)
            n = int(history)
            require(
                entry["seed"] == SEED
                and entry["targets"] == TARGETS
                and entry["fork"] == n
                and entry["prefix"] == digest(data[:n])
                and entry["suffix"] == digest(data[n:]),
                "Archived trajectory mismatch",
            )
            if tail != NEW:
                require(
                    entry["full"] == digest(data) and entry["tail"] == digest(data[JOIN:]), "Archived stream mismatch"
                )
            entries[tail] = entry
        require(len({row["hashes"][str(JOIN)] for row in entries.values()}) == 1, "Inconsistent fork")
        rows[history] = entries
    require(
        len({next(iter(r.values()))["hashes"][str(JOIN)] for r in rows.values()}) == len(HISTORIES), "Repeated fork"
    )
    return rows


def reconstruct(a, pin, data, source, *, switch=672):
    require(str(switch) in HISTORIES, "Unknown replay boundary")
    wheel, _, parent = make(a.root, a.wheels, 1701, "uniform")
    require(_fingerprint(parent) == pin["parent"] and _fingerprint(wheel) == pin["wheel"], "Parent drift")
    model = build(parent, wheel.core, SEED, "control")
    old = read(a.replay / str(SEED) / "verified.json")["hashes"]
    losses = read(a.rescue / f"{SEED}.control" / "rehearsal.json")["traces"]
    require(_fingerprint(model) == old["0"] == pin["paired"][str(SEED)]["start"], "Start drift")
    torch.manual_seed(SEED)
    model.cuda()
    opt = optimizer(model.core, "control")

    def check(step, loss):
        key = str(step)
        if step <= switch:
            block = losses[step // EVERY - 1]
            require((step, loss) == (block["step"], block["loss"]), "Historical loss drift")
            expected = old[key]
        else:
            require(loss == source["losses"][key], "Discovery loss drift")
            expected = source["hashes"][key]
        require(_fingerprint(model) == expected, "Prefix checkpoint drift")

    segment(model, opt, data[:JOIN].cuda(), 0, check)
    print("Matched checkpoints and losses through", JOIN, flush=True)
    return model, opt.state_dict(), parent


def moments(state):
    return digest(
        torch.cat(
            [slot[k].detach().cpu().flatten() for slot in state["state"].values() for k in ("exp_avg", "exp_avg_sq")]
        )
    )


def fit(dest, start, state, rng, data, tail):
    dest.mkdir()
    model = deepcopy(start)
    opt = optimizer(model.core, "control")
    opt.load_state_dict(prepare_state(model.core, state, str(JOIN)))
    initial = moments(opt.state_dict())
    require(initial == moments(state), "AdamW restore drift")
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    require(all(int(slot["step"]) == JOIN for slot in opt.state.values()), "AdamW clock drift")
    require(torch.equal(torch.get_rng_state(), rng[0]) and torch.equal(torch.cuda.get_rng_state(), rng[1]), "RNG drift")
    hashes = {JOIN: snapshot(model, dest / f"{JOIN}.pt")}
    losses = {}

    def capture(step, loss):
        if loss is not None:
            hashes[step] = snapshot(model, dest / f"{step}.pt")
            losses[step] = loss

    segment(model, opt, data[JOIN:].cuda(), JOIN, capture)
    require(all(int(slot["step"]) == LAST for slot in opt.state.values()), "Incomplete run")
    require(_fingerprint(start) == hashes[JOIN] and moments(state) == initial, "Fork modified")
    require(tuple(hashes) == tuple(range(JOIN, LAST + 1, EVERY)), "Missing snapshots")
    save(
        dest / "verified.json",
        dict(
            seed=SEED,
            tail=tail,
            fork=JOIN,
            targets=TARGETS,
            prefix=digest(data[:JOIN]),
            suffix=digest(data[JOIN:]),
            full=digest(data),
            moments=initial,
            hashes=hashes,
            losses=losses,
        ),
    )
    print("Verified", tail, LAST, losses[LAST], flush=True)


def run(a):
    pin = read(PIN)["parents"]["1701"]
    streams = generate(load(a.tokenizer), pin)
    rows = archived(streams)
    print("Verified 11 archived cells", flush=True)
    a.out.mkdir(exist_ok=False, parents=True)
    data = trajectory(streams, "672", SOURCE)
    model, state, parent = reconstruct(a, pin, data, rows["672"][SOURCE])
    torch.manual_seed(SEED)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for tail in RUNS:
        fit(a.out / str(tail), model, state, rng, trajectory(streams, "672", tail), tail)
        require(_fingerprint(parent) == pin["parent"], "Reader drift")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
