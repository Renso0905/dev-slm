"""Localize the seed 6302 exception using frozen scalar and feature interventions."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6 import BACA6
from .v6_train import stories
from .v62 import Context6
from .v63_expand import PLAN, controls, name
from .v63_gain import path
from .v63_matcher import LENGTHS
from .v63_trace import scalar
from .v64_curriculum import cues, pools
from .v64_eval import DEPTH, prompts
from .v64_train import PIN_64, label
from .v65 import decode, encode, intervene, readout, score, summarize
from .v65_panels import routes, twin
from .wheels import symbols

ARCHIVE = Path("reports/bi_liquid_v65.json")
FOCUS = 6302


def rearrange(ids, source, held, *, seed=6502):
    """New cue assignments and display orders. Retain twins, underlying rules and targets."""
    gen = torch.Generator().manual_seed(seed)
    order = torch.rand((300, 12), generator=gen).argsort(1).repeat_interleave(8, 0)
    original = ids.clone()
    moves = ids[:, :60].reshape(-1, 12, 5)
    original[:, :60] = moves.gather(1, order[..., None].expand_as(moves)).flatten(1)
    renamed = original.clone().reshape(25, 96, 63)
    words = held[torch.randperm(100, generator=gen)].reshape(25, 4)
    for i, key in enumerate(source):
        renamed.copy_(torch.where(renamed == key, words[:, i, None, None], renamed))
    return original, renamed.reshape_as(original)


def directions(ids, rings):
    """Read the demonstrated move on the source wheel. No target tokens enter this computation."""
    same, _ = routes(ids)
    require(bool((same.sum(1) == 3).all()), "Expected three matches")
    index = torch.full((int(rings.max()) + 1,), -1, dtype=torch.long)
    index[rings] = torch.arange(12).reshape_as(rings)
    x, y = index[ids[:, 0:60:5]], index[ids[:, 3:60:5]]
    require(bool(((x >= 0) & (x // 3 == y // 3) & (x != y)).all()), "Unexpected demonstration")
    steps = torch.where((y - x) % 3 == 1, 1.0, -1.0)[same].reshape(-1, 3)
    require(bool((steps == steps[:, :1]).all()) and torch.equal(steps, -twin(steps)), "Inconsistent directions")
    return steps[:, 0]


def prepare(a, ref):
    tok = load(a.tokenizer)
    train, held = pools(tok, stories(tok, a.cache, confirmation=True)[0])
    plan = read(PIN_64)
    require(digest(train) == plan["train_pool"] and digest(held) == plan["held_pool"], "Pool drift")
    batches, labels = prompts(tok, train, held)
    require(
        digest(labels) == ref["labels"] and {k: digest(x) for k, x in batches.items()} == ref["prompts"], "Panel drift"
    )
    x, y = batches["original"], batches["held"]
    u, v = rearrange(x, cues(tok)[:4], held)
    for original, new in ((x, u), (y, v)):
        require(len(torch.unique(torch.cat((original, new)), dim=0)) == 4800, "Repeated prompt")
    rings = symbols(tok)[0]
    sign = directions(x, rings)
    for view in (y, u, v):
        require(torch.equal(sign, directions(view, rings)), "Direction drift")
    return {"archive": (x, y), "reordered": (u, v)}, labels.cuda(), sign.cuda()


def endpoint(a, stage, seed, reader, old, history):
    early = stage in LENGTHS
    control = early or stage == "control"
    source = a.control / f"{name(seed)}.pt" if control else a.trials / f"{label(seed, stage)}.pt"
    system = Context6.load(source)
    meta = system.metadata()
    require(
        meta["seed"] == reader and meta["variant"] == "depth" and meta["fingerprint"] == old["fingerprint"],
        "Checkpoint drift",
    )
    if early:
        small = BACA6.build(system.memory, "3M")
        weights = a.rescue / f"{seed}.control" / f"{stage}.pt"
        small.neural.core.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        fp = small.metadata()["fingerprint"]
        require(fp == history["stages"][stage]["fingerprint"], "Ancestor drift")
        # Widening starts at zero outgoing contribution, both blocks and vocabulary delta at identity.
        return Context6.expand(small, "depth"), fp
    return system, meta["fingerprint"]


def capture(model, ids):
    out, f, values, p, _ = encode(model, ids, False)
    same, _ = routes(ids)
    oracle = torch.zeros_like(p)
    oracle[:, 3:60:5] = same / 3
    return out, f, readout(values, p), readout(values, oracle)


def orientation(context, steps):
    # Resolve only a global +/- convention from the familiar panel, never optimize on held-out scores.
    return 1 if float((context * steps).mean()) >= 0 else -1


def signal(c, expected):
    return dict(
        correct=scalar(c * expected > 0),
        signed=scalar(c * expected),
        swing=scalar((c - twin(c)).abs()),
        offset=scalar((c + twin(c)).abs() / 2),
    )


def cases(held, familiar, unit, donors, detail):
    """Select prefix states, final local features and scalar independently. No labels."""
    p, q, _, c = held
    a, b, natural, _ = familiar
    yield "oracle", p, q, c
    yield "unit", p, q, unit
    if detail:
        yield "reverse", p, q, -unit
        yield "half", p, q, unit * 0.5
        yield "zero", p, q, torch.zeros_like(unit)
        yield "centered", p, q, (c - twin(c)) / 2
        yield "query", p, b, c
        yield "prefix", a, q, c
        yield "both", a, b, c
        yield "read", p, q, natural
        yield "read_query", p, b, natural
        yield "read_prefix", a, q, natural
        yield "unit_query", p, b, unit
        for seed, donor in donors.items():
            yield f"from_{seed}", p, q, donor


@torch.inference_mode()
def measure(model, views, labels, sign, donors, detail, polarity=None):
    chunks = []
    for i in range(0, len(labels), 96):
        chunks.append(tuple(capture(model, v[i : i + 96].cuda()) for v in views))
    reads = [torch.cat([chunk[j][k] for chunk in chunks]) for j in (0, 1) for k in (2, 3)]
    if polarity is None:
        polarity = orientation(reads[0], sign)
    expected = sign * polarity
    stats = {
        k: signal(c, expected) for k, c in zip(("familiar", "familiar_oracle", "natural", "oracle"), reads, strict=True)
    }
    batches = defaultdict(list)
    for i, (original, held) in enumerate(chunks):
        sl = slice(i * 96, (i + 1) * 96)
        supplied = {k: v[sl] * polarity for k, v in donors.items()}
        batches["natural"].append(score(decode(model, held[0]), labels[sl]))
        batches["familiar"].append(score(decode(model, original[0]), labels[sl]))
        for k, p, q, c in cases(held, original, expected[sl], supplied, detail):
            batches[k].append(score(intervene(model, p, q, c), labels[sl]))
    result = summarize(batches, 8)
    return dict(polarity=polarity, signal=stats, scores=result), reads[-1] * polarity


def verify(result, old):
    for k, expected in (
        ("natural", old["held"]["natural"]),
        ("oracle", old["held"]["oracle"]),
        ("familiar", old["original"]["natural"]),
    ):
        require(all(result["scores"][k][m] == expected[m] for m in ("words", "pairs", "groups")), "Replay drift")


@torch.inference_mode()
def focal_reads(a, stage, sources, panels, history, sign):
    i = next(i for i, (_, seed) in enumerate(PLAN) if seed == FOCUS)
    system, _ = endpoint(a, stage, FOCUS, PLAN[i][0], sources[i], history[i])
    model = path(system, 5).eval()
    before = _fingerprint(model)
    model.cuda()
    natural = torch.cat([capture(model, x.cuda())[2] for x in panels["archive"][0].split(96)])
    axis = orientation(natural, sign)
    values = {
        k: torch.cat([capture(model, x.cuda())[3] for x in held.split(96)]) * axis for k, (_, held) in panels.items()
    }
    require(_fingerprint(model.cpu()) == before, "Changed donor")
    return values


def run(a):
    require(not a.dest.exists(), "Existing scorecard")
    ref = read(ARCHIVE)
    require(ref["depth"] == DEPTH and ref["gain"] == 0.625, "Inference drift")
    panels, labels, sign = prepare(a, ref)
    history = controls(a.rescue)
    records = {}
    for stage in ("remap", "both", "control", "copy", *LENGTHS):
        detail = stage in ("remap", "both")
        sources = ref["records"]["control" if stage in LENGTHS else stage]
        records[stage] = {}
        # Evaluate peers first to cache their oriented reads, then the focal model.
        order = sorted(range(len(PLAN)), key=lambda i: PLAN[i][1] == FOCUS)
        donors = {k: {} for k in panels}
        focus = focal_reads(a, stage, sources, panels, history, sign) if detail else {}
        for i in order:
            reader, seed = PLAN[i]
            old = sources[i]
            require((old["reader"], old["seed"]) == (reader, seed) and history[i]["seed"] == seed, "Pair drift")
            system, fp = endpoint(a, stage, seed, reader, old, history[i])
            before = system.metadata()
            model = path(system, 5).eval()
            saved = _fingerprint(model)
            model.cuda()
            result = dict(reader=reader, fingerprint=fp)
            for key, views in panels.items():
                if key == "reordered" and stage != "remap":
                    continue
                axis = None if key == "archive" else result["archive"]["polarity"]
                supplied = (donors[key] if seed == FOCUS else {FOCUS: focus[key]}) if detail else {}
                measured, values = measure(model, views, labels, sign, supplied, detail, axis)
                if detail and seed == FOCUS:
                    require(torch.equal(values, focus[key]), "Donor replay drift")
                if key == "archive" and stage not in LENGTHS:
                    verify(measured, old)
                donors[key][seed] = values
                result[key] = measured
            model.cpu()
            require(_fingerprint(model) == saved and system.metadata() == before, "Changed weights")
            records[stage][seed] = result
            r = result["archive"]
            print(
                stage,
                seed,
                r["polarity"],
                r["signal"]["oracle"],
                {k: v["groups"] for k, v in r["scores"].items()},
                flush=True,
            )
    save(
        a.dest,
        dict(
            depth=DEPTH,
            gain=0.625,
            labels=ref["labels"],
            prompts={k: [digest(x) for x in views] for k, views in panels.items()},
            records=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tokenizer", "cache", "control", "trials", "rescue", "dest"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
