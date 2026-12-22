"""Bi-Liquid BACA v6.8D. Replace progressively longer rehearsal suffixes at matched budgets."""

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
from .v68_receiver import START
from .v68b_train import BATCH, LAST, NEW, SEEDS, STEPS, WIDTH, plan, segment
from .v68c_train import named_state

FORKS = (0, 192, 384, 672, 960, 1152, START)
RESET = "1344_m1"
PRIOR = Path("reports/bi_liquid_v68c.json")
TARGETS = LAST * BATCH * (WIDTH - 1)


def jobs():
    for tag in (str(START), RESET, *(str(n) for n in reversed(FORKS[:-1]))):
        for seed in SEEDS:
            yield seed, tag


def offset(tag):
    require(tag == RESET or tag in {str(n) for n in FORKS}, "Invalid fork")
    return START if tag == RESET else int(tag)


def prepare_state(core, source, tag):
    state = deepcopy(source)
    n = offset(tag)
    expected = len(list(core.parameters())) if n else 0
    require(
        len(state["state"]) == expected and all(int(v["step"]) == n for v in state["state"].values()),
        "Wrong AdamW counters",
    )
    if tag == RESET:
        saved = named_state(core, source)
        for name, entry in named_state(core, state).items():
            entry["exp_avg"].zero_()
            require(torch.equal(entry["exp_avg_sq"], saved[name]["exp_avg_sq"]), "Changed second moment")
    return state


def history(a, seed, stream, pin):
    base, _, parent = make(a.root, a.wheels, 1701, "uniform")
    require(_fingerprint(parent) == pin["parent"] and _fingerprint(base) == pin["wheel"], "Parent changed")
    model = build(parent, base.core, seed, "control")
    require(_fingerprint(model) == pin["paired"][str(seed)]["start"], "Initial state changed")
    archived = read(a.rescue / f"{seed}.control" / "rehearsal.json")
    old = read(a.replay / str(seed) / "verified.json")["hashes"]
    torch.manual_seed(seed)
    model.cuda()
    opt = optimizer(model.core, "control")
    forks = {}

    def capture(n, loss):
        require(_fingerprint(model) == old[str(n)], "History fingerprint drift")
        if n:
            record = archived["traces"][n // EVERY - 1]
            require((n, loss) == (record["step"], record["loss"]), "History loss drift")
        if n in FORKS:
            forks[n] = (deepcopy(model.core.state_dict()), deepcopy(opt.state_dict()))

    capture(0, None)
    segment(model, opt, stream[:START].cuda(), 0, capture)
    require(tuple(forks) == FORKS, "Missing fork")
    print(seed, "verified all seven prefixes", flush=True)
    return model, forks, old, parent


def train(a, seed, tag, history, streams, prior, rng):
    template, forks, old, parent = history
    n = offset(tag)
    weights, state = forks[n]
    model = deepcopy(template)
    model.core.load_state_dict(weights, strict=True)
    opt = optimizer(model.core, "control")
    opt.load_state_dict(prepare_state(model.core, state, tag))
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    folder = a.out / f"{seed}.{tag}"
    folder.mkdir(exist_ok=False)
    hashes = {n: snapshot(model, folder / f"{n}.pt")}
    require(hashes[n] == old[str(n)], "Wrong fork weights")
    losses = {}

    def capture(step, loss):
        hashes[step] = snapshot(model, folder / f"{step}.pt")
        if loss is not None:
            losses[step] = loss
        if tag == str(START):
            require(hashes[step] == prior["hashes"][str(step)], "Reference checkpoint drift")
            if loss is not None:
                require(loss == prior["losses"][str(step)], "Reference loss drift")

    suffix = streams[NEW][n:]
    segment(model, opt, suffix.cuda(), n, capture)
    require(all(int(entry["step"]) == LAST for entry in opt.state.values()), "Incomplete optimizer trajectory")
    require(_fingerprint(model) == hashes[LAST] and _fingerprint(template) == old[str(START)], "Model drift")
    require(_fingerprint(parent) == read(PIN)["parents"]["1701"]["parent"], "Reader changed")
    require(tuple(hashes) == (*range(n, START, EVERY), *STEPS), "Snapshot grid drift")
    save(
        folder / "verified.json",
        dict(
            seed=seed,
            tag=tag,
            fork=n,
            targets=TARGETS,
            prefix=digest(streams[seed][:n]),
            suffix=digest(suffix),
            hashes=hashes,
            losses=losses,
        ),
    )
    print(seed, tag, "verified", LAST, losses[LAST], flush=True)


def run(a):
    pin = read(PIN)["parents"]["1701"]
    streams = plan(load(a.tokenizer), pin)
    prior = read(PRIOR)["records"]
    a.out.mkdir(parents=True, exist_ok=False)
    histories = {s: history(a, s, streams[s], pin) for s in SEEDS}
    left, right = [histories[s][1][0][0] for s in SEEDS]
    require([k for k in left if not torch.equal(left[k], right[k])] == ["match.weight"], "Non-matcher drift")
    torch.manual_seed(SEEDS[0])
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for seed, tag in jobs():
        train(a, seed, tag, histories[seed], streams, prior[str(seed)]["preserved"], rng)
    print("Verified all sixteen runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
