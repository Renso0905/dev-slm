"""Prospective paired continuations for the v6.8I three-component test."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .context_play import extended_stream
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v5_report import read
from .v63_rescue import PIN
from .v68f_train import JOIN
from .v68g_train import combine, frozen, prepare, train

PLAN = Path("reports/bi_liquid_v68i_plan.json")
LOCK = "62ec799e032802e17cb0fcd8b41ac9004034ab1a6132dbb4865711a119288105"
ROWS = ("960", "672")
STREAMS = tuple(range(680901, 680909))


def design():
    plan = read(PLAN)
    require(sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == LOCK, "v6.8I plan drift")
    return plan


def check_stream(x, s, plan, prefixes):
    entry = plan["candidates"][str(s)]
    gen = plan["generator"]
    suffix = digest(x[JOIN:])
    require(
        list(x.shape) == gen["shape"]
        and str(x.dtype) == gen["dtype"]
        and x[:, :, 1:].numel() == gen["targets_per_trajectory"]
        and digest(x) == entry["generated_stream_sha256"]
        and suffix == entry["suffix_sha256"]
        and suffix not in plan["excluded_suffix_sha256"].values(),
        "Stream drift",
    )
    for h in ROWS:
        row = plan["histories"][h]
        require(
            digest(prefixes[h]) == row["batch_sha256"]
            and digest(combine(prefixes[h], x)) == row["planned_trajectory_sha256"][str(s)],
            "History drift",
        )


def run(a):
    plan = design()
    pin = read(PIN)["parents"]["1701"]
    prefixes, streams, archive = prepare(a.tokenizer, pin, frozen())
    require(
        {str(s): digest(x[JOIN:]) for s, x in streams.items()} == plan["excluded_suffix_sha256"], "Prior suffix drift"
    )
    tok = load(a.tokenizer)
    for s in STREAMS:
        x = extended_stream(tok, s, review=True, shuffle=False)
        audit_rules(tok, {"single": x})
        check_stream(x, s, plan, prefixes)
        streams[s] = x
    require(len({digest(x[JOIN:]) for x in streams.values()}) == len(streams), "Duplicate suffix")
    print("All 16 planned trajectories matched. Verified 19 distinct tails.", flush=True)
    train(a, plan, pin, prefixes, streams, archive, ROWS, STREAMS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
