"""Cross the two archived matcher starts and training streams on reader 1701."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_memory import Sessions
from .balance_report import LIVE
from .balance_train import stories
from .context_attention import make
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6 import BACA6
from .v6_balanced_train import continue_fit
from .v6_train import stories as continuation_stories
from .v6_train import streams
from .v62 import Context6
from .v63_expand import controls, expand
from .v63_matcher import LENGTHS, PAIRS, TARGETS, build, curriculum
from .v63_rescue import PIN, diagnostics, fit_stage, prepare_probe, snapshot
from .v64_curriculum import curriculum as remap
from .v64_curriculum import pools
from .v64_train import PIN_64, label

READER = 1701
SEEDS = PAIRS[READER]
HISTORY = Path("reports/bi_liquid_v65_seed.json")


def cells():
    return [(i, i) for i in SEEDS] + [(i, j) for i in SEEDS for j in SEEDS if i != j]


def tag(init, stream):
    return f"m{init}.s{stream}"


def validate_start(model, init, pin):
    group = pin["parents"][str(READER)]
    require(_fingerprint(model.core.match) == pin["matchers"][str(init)], "Wrong matcher")
    require(_fingerprint(model) == group["paired"][str(init)]["start"], "Wrong start")


def check_inputs(data, seed, group):
    expected = group["paired"][str(seed)]["streams"]
    require(tuple(data) == tuple(LENGTHS) and {k: len(v) for k, v in data.items()} == LENGTHS, "Stage drift")
    require({k: digest(v) for k, v in data.items()} == expected, "Wrong training stream")
    return expected


def stage_model(a, parent, init, stream, stage, fp):
    original = init == stream
    folder = a.rescue / f"{init}.control" if original else a.out / tag(init, stream)
    small = BACA6.build(parent, "3M")
    state = torch.load(folder / f"{stage}.pt", map_location="cpu", weights_only=True)
    small.neural.core.load_state_dict(state, strict=True)
    require(small.metadata()["fingerprint"] == fp, "Stage reload drift")
    return small


def original(a, parent, seed, history):
    archive = read(HISTORY)["records"]
    stages = {}
    for stage in LENGTHS:
        fp = archive[stage][str(seed)]["fingerprint"]
        require(fp == history["stages"][stage]["fingerprint"], "Unmatched ancestor")
        stage_model(a, parent, seed, seed, stage, fp)
        stages[stage] = fp
    final = Context6.load(a.trials / f"{label(seed, 'remap')}.pt")
    expected = archive["remap"][str(seed)]["fingerprint"]
    require(
        final.metadata()["fingerprint"] == expected and final.metadata()["parent"] == _fingerprint(parent),
        "Wrong archived remap",
    )
    return stages


def train_small(a, tok, base, parent, init, stream, data, pin, probe):
    group = pin["parents"][str(READER)]
    folder = a.out / tag(init, stream)
    folder.mkdir()
    model = build(parent, base.core, init, "control")
    validate_start(model, init, pin)
    hashes = check_inputs(data, stream, group)
    live = Sessions(parent, tok)
    require(live.measure() == LIVE, "Initial memory drift")
    torch.manual_seed(stream)
    model.cuda()
    first = diagnostics(model, **probe)
    require(abs(first["match"] - group["cross"][str(init)]["match"]) < 1e-6, "Initial attention drift")
    save(folder / "initial.json", dict(init=init, stream=stream, hashes=hashes, first=first))
    stages = {}
    rng = torch.cuda.get_rng_state()
    for stage, rows in data.items():

        def measure(step, loss):
            row = dict(step=step, loss=loss, **diagnostics(model, **probe))
            if step % 384 == 0:
                print(folder.name, stage, step, "loss", loss, "match", row["match"], flush=True)
            return row

        traces = fit_stage(model, rows.cuda(), "control", measure, live.revise if stage == "balanced" else None)
        fp = snapshot(model, folder / f"{stage}.pt")
        stages[stage] = fp
        save(folder / f"{stage}.json", dict(fingerprint=fp, traces=traces))
        print("Saved", folder.name, stage, fp, flush=True)
        if init == stream:
            # Recreate only the original rehearsal endpoint as a determinism check.
            require(stage == "rehearsal", "Wrong replay stage")
            break
    require(torch.equal(rng, torch.cuda.get_rng_state()), "Unexpected stochastic CUDA operation")
    model.cpu()
    require(_fingerprint(parent) == group["parent"], "Protected parent drift")
    if init == stream:
        expected = read(HISTORY)["records"]["rehearsal"][str(init)]["fingerprint"]
        require(stages["rehearsal"] == expected, "Rehearsal replay drift")
        print("Exact rehearsal replay", init, expected, flush=True)
        return stages
    require(live.revised and live.measure() == LIVE, "Protected memory drift")
    save(folder / "complete.json", dict(stages=stages, targets=TARGETS, protected=LIVE))
    return stages


def continuation(a, tok, parent, init, stream, stages, seed, text, train, held):
    small = stage_model(a, parent, init, stream, "balanced", stages["balanced"])
    mixed = streams(tok, seed, text)["mixed"]
    system, schedule, info = expand(small, seed, mixed)
    variants, stats = remap(tok, mixed, seed, train, held)
    batch = variants["remap"]
    pin = next(x for x in read(PIN_64)["seeds"] if x["seed"] == seed)
    expected = pin["arms"]["remap"]
    info.update(stream=digest(batch), curriculum="remap")
    require(
        stats == pin["stats"] and all(info[k] == expected[k] for k in info if k not in ("source", "start")),
        "Continuation drift",
    )
    if init == stream == seed:
        require(info["start"] == expected["start"] and info["source"] == expected["source"], "Expansion drift")
        return
    key = f"{tag(init, stream)}.r{seed}"
    info.update(matcher_seed=init, upstream_stream=stream)
    continue_fit(a, tok, READER, batch, key, system, info, step_depth=schedule.__getitem__)


def run(a):
    tok = load(a.tokenizer)
    pin = read(PIN)
    group = pin["parents"][str(READER)]
    base, _, parent = make(a.root, a.wheels, READER, "uniform")
    require(_fingerprint(parent) == group["parent"] and _fingerprint(base) == group["wheel"], "Reader or wheel drift")
    text, mon = stories(tok, a.cache)
    probe = prepare_probe(tok, text, mon["audit"], pin)
    data = {}
    history = {r["seed"]: r for r in controls(a.rescue)}
    stages = {}
    for seed in SEEDS:
        model = build(parent, base.core, seed, "control")
        validate_start(model, seed, pin)
        data[seed] = curriculum(tok, seed, text)
        check_inputs(data[seed], seed, group)
        stages[seed, seed] = original(a, parent, seed, history[seed])
    later = continuation_stories(tok, a.cache)[0]
    train, held = pools(tok, later)
    plan = read(PIN_64)
    require(digest(train) == plan["train_pool"] and digest(held) == plan["held_pool"], "Remap pool drift")
    for seed in SEEDS:
        continuation(a, tok, parent, seed, seed, stages[seed, seed], seed, later, train, held)
    print("Verified all original checkpoints, starts and stream hashes", flush=True)
    a.out.mkdir(parents=True, exist_ok=a.replay_only)
    if a.replay_only:
        for seed in SEEDS:
            train_small(a, tok, base, parent, seed, seed, data[seed], pin, probe)
        return
    for init, stream in cells():
        if init == stream:
            continue
        stages[init, stream] = train_small(a, tok, base, parent, init, stream, data[stream], pin, probe)
    for init, stream in cells():
        if init == stream:
            continue
        continuation(a, tok, parent, init, stream, stages[init, stream], stream, later, train, held)
    print("Both crossed continuations complete", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("tokenizer", "cache", "root", "wheels", "rescue", "trials", "out"):
        p.add_argument(arg, type=Path)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument(
        "--replay-only", action="store_true", help="Verify both original rehearsal fits in the cross directory"
    )
    run(p.parse_args())
