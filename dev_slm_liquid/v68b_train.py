"""Bi-Liquid BACA v6.8B. Fork exact rehearsal states and vary one 96-update window."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule

from .context_attention import make
from .context_play import BATCH, WIDTH, extended_stream
from .efficiency import vocabulary_loss
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_matcher import LENGTHS, build, optimizer, set_rates
from .v63_rescue import EVERY, PIN, snapshot
from .v63_trace import scalar
from .v68_receiver import END, START
from .wheels import LOOPS

SEEDS = (6301, 6302)
ARMS = ("original", "exchanged", "reordered", "independent")
NEW, ORDER = 680201, 680202
LAST = LENGTHS["rehearsal"]
STEPS = (*range(START, END, 4), *range(END, LAST + 1, EVERY))


def permutation():
    indices = torch.arange(END - START)
    result = indices.clone()
    rng = torch.Generator().manual_seed(ORDER)
    for review in (False, True):
        slot = indices[(indices % 3 == 2) == review]
        result[slot] = slot[torch.randperm(len(slot), generator=rng)]
    return result


def windows(streams, seed):
    other = next(i for i in SEEDS if i != seed)
    own = streams[seed][START:END]
    return dict(
        original=own,
        exchanged=streams[other][START:END],
        reordered=own[permutation()],
        independent=streams[NEW][START:END],
    )


def plan(tok, pin):
    streams = {s: extended_stream(tok, s, review=True, shuffle=False) for s in (*SEEDS, NEW)}
    for s, data in streams.items():
        require(data.shape == (LAST, BATCH, WIDTH), "Budget mismatch")
        if s in SEEDS:
            require(digest(data) == pin["paired"][str(s)]["streams"]["rehearsal"], "Stream drift")
        audit_rules(tok, {"single": data})
    for seed in SEEDS:
        require(len({digest(v) for v in windows(streams, seed).values()}) == len(ARMS), "Repeated arm")
    return streams


def segment(model, opt, rows, offset, capture):
    """Keep the original absolute step, warmup and decay across the fork."""
    schedule = WSDSchedule(LAST, 24, 96)
    params = list(model.core.parameters())
    losses = []
    model.train()
    for step, batch in enumerate(rows, offset):
        set_rates(opt, schedule, step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, ran = model.forward_hidden(batch[:, :-1], num_loops=LOOPS)
            loss = vocabulary_loss(model, h, batch[:, 1:], 0)
        require(ran == LOOPS, "Depth drift")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        n = step + 1
        if n % EVERY == 0:
            opt.zero_grad(set_to_none=True)
            capture(n, scalar(torch.stack(losses)))
            losses.clear()
        elif START < n < END and n % 4 == 0:
            capture(n, None)
    require(not losses, "Unmatched loss block")
    model.eval()


def prefix(a, seed, stream, pin):
    base, _, parent = make(a.root, a.wheels, 1701, "uniform")
    require(_fingerprint(parent) == pin["parent"] and _fingerprint(base) == pin["wheel"], "Parent drift")
    model = build(parent, base.core, seed, "control")
    require(_fingerprint(model) == pin["paired"][str(seed)]["start"], "Start drift")
    ref = read(a.rescue / f"{seed}.control" / "rehearsal.json")
    old = read(a.replay / str(seed) / "verified.json")["hashes"]
    require(old[str(LAST)] == ref["fingerprint"], "Wrong control")
    if seed == 6302:
        old.update(read(a.replay / str(seed) / "fine" / "verified.json")["hashes"])
    losses = {t["step"]: t["loss"] for t in ref["traces"]}
    torch.manual_seed(seed)
    model.cuda()
    opt = optimizer(model.core, "control")

    def check(n, loss):
        require(loss == losses[n] and _fingerprint(model) == old[str(n)], "Prefix drift")

    segment(model, opt, stream[:START].cuda(), 0, check)
    require(all(int(v["step"]) == START for v in opt.state.values()), "Wrong optimizer step")
    print(seed, "verified prefix", START, flush=True)
    return model, parent, deepcopy(opt.state_dict()), torch.get_rng_state(), torch.cuda.get_rng_state(), old, losses


def branch(a, pin, seed, fork, arm, window, suffix):
    base, parent, state, cpu, gpu, old, losses = fork
    model = deepcopy(base)
    opt = optimizer(model.core, "control")
    opt.load_state_dict(deepcopy(state))
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    folder = a.out / f"{seed}.{arm}"
    folder.mkdir(exist_ok=False)
    hashes = {START: snapshot(model, folder / f"{START}.pt")}
    require(hashes[START] == old[str(START)], "Fork drift")
    trace = {}

    def capture(n, loss):
        fp = snapshot(model, folder / f"{n}.pt")
        hashes[n] = fp
        if arm == "original" and str(n) in old:
            require(fp == old[str(n)], f"Replay drift at {n}")
        if loss is not None:
            if arm == "original":
                require(loss == losses[n], f"Loss drift at {n}")
            trace[n] = loss
            if n in (END, LAST):
                print(seed, arm, n, loss, flush=True)

    rows = torch.cat((window, suffix))
    require(len(rows) == LAST - START, "Continuation budget drift")
    segment(model, opt, rows.cuda(), START, capture)
    require(tuple(hashes) == STEPS and _fingerprint(model) == hashes[LAST], "Snapshot drift")
    require(_fingerprint(parent) == pin["parent"] and _fingerprint(base) == hashes[START], "Fork changed")
    require(all(int(v["step"]) == LAST for v in opt.state.values()), "Wrong final step")
    save(
        folder / "verified.json",
        dict(
            seed=seed,
            arm=arm,
            window=digest(window),
            suffix=digest(suffix),
            hashes=hashes,
            losses=trace,
            targets=rows.numel() // WIDTH * (WIDTH - 1),
        ),
    )


def run(a):
    pin = read(PIN)["parents"]["1701"]
    streams = plan(load(a.tokenizer), pin)
    a.out.mkdir(parents=True, exist_ok=False)
    forks = {seed: prefix(a, seed, streams[seed], pin) for seed in SEEDS}
    for arm in ARMS:
        for seed in SEEDS:
            branch(a, pin, seed, forks[seed], arm, windows(streams, seed)[arm], streams[seed][END:])
    print("Verified all eight continuations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
