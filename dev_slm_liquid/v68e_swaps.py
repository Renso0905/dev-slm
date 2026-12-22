"""Exploratory reciprocal swaps for v6.8E fits that passed the strength screen."""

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
from .v68e_eval import strong
from .v68e_train import LATE, SEED, folder


def comparisons(rows):
    cases = set()
    for arm, row in rows.items():
        if strong(row["trace"]):
            right = next(i for i in LATE if row["trace"][str(i)]["corrected"]["groups"] >= 35)
            cases.update(((arm, right), ("960", right)))
    return sorted(cases)


def run(a):
    require(not a.report.exists(), "Existing report")
    data = read(a.main)
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    require(digest(x.cpu()) == data["prompts"] and digest(y.cpu()) == data["labels"], "Panel drift")
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    records = {}
    for stream, rows in data["records"].items():
        for arm, right in comparisons(rows):
            dest = folder(a.out, int(stream), arm)
            require(read(dest / "verified.json")["hashes"] == rows[arm]["hashes"], "Snapshot drift")
            steps = [right - EVERY, right]
            models = [checkpoint(small, dest, i).cuda() for i in steps]
            cells = evaluate(models, x, y, ["0000", "0010", "1101", "1111"])["cells"]
            for side, i in enumerate(steps):
                ref = rows[arm]["trace"][str(i)]
                own = cells[f"{side}." + str(side) * 4]
                require(
                    all(own[k] == v for k, v in ref["corrected"].items())
                    and own["aligned"] == ref["aligned"]
                    and abs(own["D"] - ref["D"]) < 1e-6,
                    "Identity mismatch",
                )
            key = f"{stream}.{arm}.{right}"
            records[key] = dict(stream=int(stream), arm=arm, steps=steps, cells=cells)
            print(key, {k: (v["D"], v["groups"]) for k, v in cells.items()}, flush=True)
    save(a.report, dict(prompts=data["prompts"], labels=data["labels"], records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "cache", "out", "main", "report"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
