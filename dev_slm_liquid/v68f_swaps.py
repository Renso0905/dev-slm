"""Exploratory recurrence swaps at the first late sample with 35 corrected groups."""

import argparse
from pathlib import Path

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v63_rescue import EVERY
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_receiver import checkpoint, evaluate
from .v68e_train import LATE, SEED
from .v68f_train import RUNS


def crossing(trace):
    return next((i for i in LATE if trace[str(i)]["corrected"]["groups"] >= 35), None)


def run(a):
    require(not a.report.exists(), "Existing report")
    data = read(a.main)
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    require(digest(x.cpu()) == data["prompts"] and digest(y.cpu()) == data["labels"], "Panel drift")
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    records = {}
    for tail in RUNS:
        record = data["records"][str(tail)]
        right = crossing(record["trace"])
        if right is None:
            records[tail] = None
            continue
        dest = a.out / str(tail)
        require(read(dest / "verified.json")["hashes"] == record["hashes"], "Snapshot drift")
        steps = [right - EVERY, right]
        models = [checkpoint(small, dest, i).cuda() for i in steps]
        cells = evaluate(models, x, y, ["0000", "0010", "1101", "1111"])["cells"]
        for side, i in enumerate(steps):
            ref = record["trace"][str(i)]
            own = cells[f"{side}." + str(side) * 4]
            require(
                all(own[k] == v for k, v in ref["corrected"].items())
                and own["aligned"] == ref["aligned"]
                and abs(own["D"] - ref["D"]) < 1e-6,
                "Identity mismatch",
            )
        records[tail] = dict(steps=steps, cells=cells)
        print(tail, steps, {k: (v["D"], v["groups"]) for k, v in cells.items()}, flush=True)
    save(a.report, dict(prompts=data["prompts"], labels=data["labels"], records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "cache", "out", "main", "report"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
