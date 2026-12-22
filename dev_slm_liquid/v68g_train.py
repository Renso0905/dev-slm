"""v6.8G. Replay three fixed histories, then branch onto the same four fresh tails."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_play import extended_stream
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_rescue import EVERY, PIN
from .v68b_train import LAST, NEW
from .v68d_train import TARGETS
from .v68e_train import SEED, generate
from .v68f_train import HISTORIES, JOIN, SOURCE, archived, fit, moments, reconstruct, trajectory

PLAN = Path("reports/bi_liquid_v68g_plan.json")
LOCK = "0e2ace54ab99e1538d72bd35419b9d6cf9dacb81335f435698433f14e800b042"
TAILS = (680701, 680702, 680703, 680704)


def frozen():
    plan = read(PLAN)
    require(sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == LOCK, "Frozen plan changed")
    return plan


def combine(prefix, stream):
    require(len(prefix) == JOIN and len(stream) == LAST, "Wrong batch count")
    return torch.cat((prefix, stream[JOIN:]))


def prepare(tokenizer, pin, plan):
    gen = plan["generator"]
    require(sha256(tokenizer.read_bytes()).hexdigest() == gen["tokenizer_sha256"], "Tokenizer drift")
    require(torch.__version__ == gen["torch_version"], "Torch version drift")
    tok = load(tokenizer)
    streams = generate(tok, pin)
    archive = archived(streams)
    seen = {digest(x[JOIN:]) for x in streams.values()}
    require(set(plan["excluded_v68f_suffix_sha256"].values()) <= seen, "Old suffix drift")
    prefixes = {h: trajectory(streams, h, NEW)[:JOIN].clone() for h in HISTORIES}
    for h, prefix in prefixes.items():
        require(digest(prefix) == plan["histories"][h]["batch_sha256"], "Prefix drift")
    for s in TAILS:
        x = extended_stream(tok, s, review=True, shuffle=False)
        audit_rules(tok, {"single": x})
        suffix = digest(x[JOIN:])
        require(
            list(x.shape) == gen["shape"]
            and str(x.dtype) == gen["dtype"]
            and x[:, :, 1:].numel() == gen["targets_per_trajectory"] == TARGETS
            and suffix not in seen
            and plan["candidates"][str(s)] == dict(generated_stream_sha256=digest(x), suffix_sha256=suffix),
            "New stream drift",
        )
        seen.add(suffix)
        for h, prefix in prefixes.items():
            expected = plan["histories"][h]["planned_trajectory_sha256"][str(s)]
            require(digest(combine(prefix, x)) == expected, "Trajectory drift")
        streams[s] = x
    return prefixes, streams, archive


def validate(info, plan, h, s, initial):
    row = plan["histories"][h]
    require(
        info["seed"] == SEED
        and info["tail"] == s
        and info["fork"] == JOIN
        and info["targets"] == TARGETS
        and info["prefix"] == row["batch_sha256"]
        and info["suffix"] == plan["candidates"][str(s)]["suffix_sha256"]
        and info["full"] == row["planned_trajectory_sha256"][str(s)]
        and info["moments"] == initial
        and info["hashes"][str(JOIN)] == row["archived_model_fingerprint"]
        and tuple(map(int, info["hashes"])) == tuple(range(JOIN, LAST + 1, EVERY))
        and tuple(map(int, info["losses"])) == tuple(range(JOIN + EVERY, LAST + 1, EVERY)),
        "Unmatched continuation",
    )


def run(a):
    plan = frozen()
    pin = read(PIN)["parents"]["1701"]
    prefixes, streams, archive = prepare(a.tokenizer, pin, plan)
    print("Matched all planned batches and 11 archived reference cells", flush=True)
    train(a, plan, pin, prefixes, streams, archive, HISTORIES, TAILS)


def train(a, plan, pin, prefixes, streams, archive, histories, tails):
    """Run only after the study-specific manifest and trajectory checks."""
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "plan.json", plan)
    for h in histories:
        row = a.out / h
        row.mkdir()
        source = archive[h][SOURCE if h == "672" else NEW]
        print("Replaying history", h, flush=True)
        model, state, parent = reconstruct(a, pin, prefixes[h], source, switch=int(h))
        require(_fingerprint(model) == plan["histories"][h]["archived_model_fingerprint"], "Fork drift")
        initial = moments(state)
        torch.manual_seed(SEED)
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        fork = dict(moments=initial, cpu=digest(rng[0]), cuda=digest(rng[1]))
        if "fork" in plan["histories"][h]:
            require(fork == plan["histories"][h]["fork"], "Optimizer or RNG drift")
        save(row / "fork.json", fork)
        for s in tails:
            folder = row / str(s)
            fit(folder, model, state, rng, combine(prefixes[h], streams[s]), s)
            validate(read(folder / "verified.json"), plan, h, s, initial)
            require(_fingerprint(parent) == pin["parent"], "Reader drift")
        print("Verified", len(tails), "continuations for", h, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
