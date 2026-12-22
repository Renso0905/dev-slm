"""Expand the six v6.3 control endpoints using the unchanged v6.2 Variable Depth recipe."""

import argparse
from pathlib import Path

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_report import read
from .v6 import BACA6
from .v6_balanced_train import REFERENCE, continue_fit
from .v6_train import POSITIONS, stories, streams
from .v62 import Context6
from .v62_train import depths
from .v63_rescue import PIN, assignments
from .v63_rescue_report import compact
from .wheel_eval import predict
from .wheels import LOOPS

PLAN = tuple((lineage, seed) for lineage, seed, _ in assignments())


def name(seed):
    return f"{seed}.v63.depth"


def controls(folder):
    pin = read(PIN)
    archived = read(folder / "summary.json")["records"]["control"]
    rows = []
    for lineage, seed in PLAN:
        raw = read(folder / f"{seed}.control" / "result.json")
        row = compact(raw, lineage, seed, "control", pin)
        require(row["initial"] == row["paired"] and row["retained"], "Wrong control endpoint")
        rows.append(row)
    require(rows == archived, "Control summary drift")
    return rows


def restore(root, folder, row):
    lineage, seed = row["parent"], row["seed"]
    require((lineage, seed) in PLAN, "Invalid lineage")
    bank, fp = parent(root, lineage)
    require(fp == read(PIN)["parents"][str(lineage)]["parent"], "Wrong reader")
    small = BACA6.build(bank, "3M")
    weights = folder / f"{seed}.control" / "balanced.pt"
    small.neural.core.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    require(small.metadata()["fingerprint"] == row["stages"]["balanced"]["fingerprint"], "Wrong 3M endpoint")
    return small


def expand(small, seed, rows):
    system = Context6.expand(small, "depth")
    require(system.budget()["entries"] == 5_992_697, "Expansion budget changed")
    ids = rows[0, :, :-1]
    before, after = (predict(x.neural, ids, LOOPS) for x in (small, system))
    torch.testing.assert_close(before[0], after[0], atol=2e-5, rtol=1e-5)
    require(all(torch.equal(x, y) for x, y in zip(before[1:], after[1:], strict=True)), "Initial decoding changed")
    schedule = depths(seed, "depth")
    provenance = dict(
        training_seed=seed,
        source=small.metadata()["fingerprint"],
        start=system.metadata()["fingerprint"],
        arm="mixed",
        positions=POSITIONS,
        stream=digest(rows),
        depth_digest=digest(torch.tensor(schedule)),
    )
    return system, schedule, provenance


def prepare(a, tok):
    text, _ = stories(tok, a.cache)
    require(digest(text) == read(REFERENCE)["story_pool"], "Wrong continuation story pool")
    ready = []
    for row in controls(a.rescue):
        seed = row["seed"]
        small = restore(a.root, a.rescue, row)
        rows = streams(tok, seed, text)["mixed"]
        system, schedule, info = expand(small, seed, rows)
        ready.append((system, rows, schedule, info))
        print("VERIFIED", seed, "reader", row["parent"], "source", info["source"], flush=True)
    for key in ("source", "start", "stream", "depth_digest"):
        require(len({info[key] for *_, info in ready}) == len(PLAN), f"Duplicate {key}")
    return ready


def run(a):
    tok = load(a.tokenizer)
    ready = prepare(a, tok)
    manifest = [info for *_, info in ready]
    if a.preflight:
        a.out.mkdir(parents=True, exist_ok=False)
        save(a.out / "plan.json", manifest)
        return
    require(read(a.out / "plan.json") == manifest, "Preflight mismatch")
    print(torch.__version__, torch.cuda.get_device_name(), POSITIONS, "targets per fit", flush=True)
    for system, rows, schedule, info in ready:
        seed = info["training_seed"]
        # The v6.2 bundle and reader filename use the inherited lineage. The data,
        # depth schedule, output filename and provenance use the fresh training seed.
        continue_fit(a, tok, system.memory.seed, rows, name(seed), system, info, step_depth=schedule.__getitem__)
        print("COMPLETE", seed, flush=True)
    print("ALL SIX EXPANSIONS COMPLETE", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "rescue", "out"):
        p.add_argument(key, type=Path)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument(
        "--preflight", action="store_true", help="Verify all six starts and freeze a new plan without fitting"
    )
    run(p.parse_args())
