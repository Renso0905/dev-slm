"""v6.8E. Replicate the 6301 rehearsal switch on four fixed new streams."""

import argparse
from pathlib import Path

import torch

from .context_play import extended_stream
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_rescue import EVERY, PIN
from .v68b_train import LAST, NEW, plan
from .v68d_eval import validate
from .v68d_train import history, train

SEED = 6301
FRESH = (680501, 680502, 680503, 680504)
ARMS = ("672", "960", "1152", "block")
LATE = tuple(range(1728, LAST + 1, EVERY))
REFERENCE = Path("reports/bi_liquid_v68d.json")


def fork(arm):
    require(arm in ARMS, "Unknown arm")
    return 960 if arm == "block" else int(arm)


def mix(streams, stream, arm):
    require(stream in FRESH, "Not a replication stream")
    n = fork(arm)
    rows = streams[stream].clone()
    rows[:n] = streams[SEED][:n]
    if arm == "block":
        rows[960:1152] = streams[NEW][960:1152]
    return rows


def generate(tok, pin):
    streams = plan(tok, pin)
    for stream in FRESH:
        rows = extended_stream(tok, stream, review=True, shuffle=False)
        require(rows.shape == streams[SEED].shape, "Wrong budget")
        audit_rules(tok, {"single": rows})
        streams[stream] = rows
    for lo, hi in ((672, 960), (960, 1152), (1152, LAST)):
        require(len({digest(x[lo:hi]) for x in streams.values()}) == len(streams), "Repeated interval")
    ref = read(REFERENCE)["records"][str(SEED)]["960"]
    require(digest(streams[NEW][960:]) == ref["suffix"], "Discovery stream changed")
    return streams


def folder(out, stream, arm):
    return out / f"{stream}.{arm}" / f"{SEED}.{fork(arm)}"


def verify(info, streams, stream, arm, archived):
    data = mix(streams, stream, arm)
    tag = str(fork(arm))
    validate(info, SEED, tag, {SEED: streams[SEED], NEW: data}, archived[tag]["hashes"])
    if arm == "block":
        for step in ("1056", "1152"):
            for field in ("hashes", "losses"):
                require(info[field][step] == archived["960"][field][step], "Discovery block drift")
    return dict(
        stream=stream,
        arm=arm,
        full=digest(data),
        early=digest(data[672:960]),
        block=digest(data[960:1152]),
        tail=digest(data[1152:]),
        **info,
    )


def run(a):
    pin = read(PIN)["parents"]["1701"]
    streams = generate(load(a.tokenizer), pin)
    archived = read(REFERENCE)["records"][str(SEED)]
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "plan.json", dict(seed=SEED, streams={s: digest(streams[s]) for s in FRESH}, arms=ARMS, late=LATE))
    start = history(a, SEED, streams[SEED], pin)
    torch.manual_seed(SEED)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for stream in FRESH:
        for arm in ARMS:
            dest = folder(a.out, stream, arm)
            dest.parent.mkdir()
            print("Starting", stream, arm, flush=True)
            # Reuse the v6.8D optimizer restore, learning rates and checkpoint checks.
            data = mix(streams, stream, arm)
            train(
                argparse.Namespace(out=dest.parent),
                SEED,
                str(fork(arm)),
                start,
                {SEED: streams[SEED], NEW: data},
                None,
                rng,
            )
            record = verify(read(dest / "verified.json"), streams, stream, arm, archived)
            save(dest / "matched.json", record)
    print("Verified all 16 v6.8E continuations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
