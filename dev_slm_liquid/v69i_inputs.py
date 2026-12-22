"""Build and pin an independent v6.9I replication without training or model scoring."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_attention import make
from .context_play import extended_stream
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v63_matcher import build
from .v69_train import START
from .v69_train import design as original
from .v69b_train import design as prior_b
from .v69b_train import schedule
from .v69c_train import LOCK as TRAIN
from .v69c_train import design as prior_c
from .v69h_panels import panels
from .v69h_rules import LOCK as TEST
from .v69h_rules import design as prior_h


def questions(a, s):
    h = prior_h()
    past, _, hashes = panels(a, h)
    require(hashes == h["panel"], "H input drift")
    return panels(a, s, exclude=(x for order in past.values() for x in order.values()))


def validate_inputs(s):
    c, h = prior_c(), prior_h()
    require(s["v69c_plan"] == TRAIN and s["v69h_plan"] == TEST, "Wrong parents")
    require(
        all(
            s[k] == h[k] for k in ("default", "reader", "schedule", "ages", "depth", "gain", "cells", "routes", "gates")
        ),
        "Protocol drift",
    )
    require(
        s["generator"] == c["generator"]
        and s["intervention"] == c["intervention"]
        and s["schedule_hash"] == digest(torch.tensor(schedule(0))),
        "Training drift",
    )
    require(s["ages"] == c["primary"] and s["reader"] == 1703 and s["schedule"] == "early", "Invalid cohort")
    pairs = s["pairs"]
    require(len(pairs) == 12 and s["training_targets"] == 12 * c["generator"]["targets_per_trajectory"], "Wrong budget")
    old = original()["pairs"] + prior_b()["pairs"] + c["blocks"]
    for k in ("seed", "stream", "batches", "prefix", "suffix"):
        values = {p[k] for p in pairs}
        require(len(values) == 12 and values.isdisjoint(p[k] for p in old), "Repeated training input")
    parent = next(line for line in c["blocks"][0]["lineages"] if line["reader"] == 1703)
    require(
        all(all(p[k] == parent[k] for k in ("reader", "parent", "wheel")) for p in pairs), "Wrong inherited weights"
    )
    require(len({p["start"] for p in pairs}) == len({p["matcher"] for p in pairs}) == 12, "Repeated initialization")
    require(
        set(s["orders"]) == set(h["orders"]) and set(s["orders"].values()).isdisjoint(h["orders"].values()),
        "Repeated layouts",
    )


def freeze(a):
    c, h = prior_c(), prior_h()
    gen = c["generator"]
    require(
        sha256(a.tokenizer.read_bytes()).hexdigest() == gen["tokenizer_sha256"]
        and torch.__version__ == gen["torch_version"],
        "Generator drift",
    )
    s = {
        k: h[k] for k in ("issue", "default", "reader", "schedule", "ages", "depth", "gain", "cells", "routes", "gates")
    }
    s.update(
        base="4642d1c71d77c9f83003d237dab8ce271a17b422",
        v69c_plan=TRAIN,
        v69h_plan=TEST,
        generator=gen,
        intervention=c["intervention"],
        schedule_hash=digest(torch.tensor(schedule(0))),
        training_targets=12 * gen["targets_per_trajectory"],
        pairs=[],
        seed=698501,
        draw_seed=698502,
        orders={f"order{i}": 698510 + i for i in range(1, 6)},
    )
    tok = load(a.tokenizer)
    wheel, _, parent = make(a.root, a.wheels, 1703, "uniform")
    for i in range(12):
        seed, stream = 698101 + i, 698301 + i
        model = build(parent, wheel.core, seed, "control")
        x = extended_stream(tok, stream, review=True, shuffle=False)
        audit_rules(tok, {"single": x})
        require(list(x.shape) == gen["shape"] and x[:, :, 1:].numel() == gen["targets_per_trajectory"], "Wrong stream")
        s["pairs"].append(
            dict(
                seed=seed,
                stream=stream,
                reader=1703,
                parent=_fingerprint(parent),
                wheel=_fingerprint(wheel),
                start=_fingerprint(model),
                matcher=_fingerprint(model.core.match),
                batches=digest(x),
                prefix=digest(x[:START]),
                suffix=digest(x[START:]),
            )
        )
    validate_inputs(s)
    print("Pinned 12 initializations and streams", s["training_targets"], flush=True)
    data, y, s["panel"] = questions(a, s)
    print("Fresh questions", len(data) * len(y) * len(s["cells"]), s["panel"]["redraws"], flush=True)
    with a.report.open("x", encoding="utf8") as f:
        f.write(json.dumps(s, indent=2) + "\n")
    print(sha256(json.dumps(s, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "wheels", "cache", "report"):
        parser.add_argument(k, type=Path)
    freeze(parser.parse_args())
