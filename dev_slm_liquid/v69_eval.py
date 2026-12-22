"""Evaluate v6.9 snapshots on the unchanged developmental panels without the training lookup."""

import argparse
from pathlib import Path

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v68_receiver import checkpoint
from .v68j_eval import measure, reference_panels
from .v68j_train import plan as reference_plan
from .v69_rules import decisions
from .v69_train import ARMS, LAST, LOCK, START, design, validate


def evaluate(folder, small, nodes, spec, panels, *, grid=None):
    _, y, direction, held, other = panels
    if grid is None:
        grid = {"prefix": [START], **dict.fromkeys(ARMS, spec["evaluation"][1:])}
    result = {}
    for arm, ages in grid.items():
        dest = folder / arm
        require(read(dest / "verified.json") == nodes[arm], "Snapshot provenance drift")
        rows = {}
        for age in ages:
            model = checkpoint(small, dest, age).cuda()
            before = _fingerprint(model)
            # Use only the held tokens and masks. No fixed donor read crosses lineages.
            row = measure(model, held, y, direction)
            if age == LAST:
                row["reassigned"] = measure(model, other, y, direction)
            require(_fingerprint(model) == before, "Evaluation changed weights")
            rows[str(age)] = row
        result[arm] = rows
    return result


def run(a):
    spec = design()
    meta = read(a.out / "verified.json")
    require(
        not a.report.exists()
        and meta["plan_sha256"] == LOCK
        and read(a.out / "plan.json") == spec
        and set(meta["records"]) == {str(p["seed"]) for p in spec["pairs"]},
        "Incomplete training or wrong output",
    )
    for pair in spec["pairs"]:
        validate(pair, meta["records"][str(pair["seed"])])
    records, hashes, control = collect(a, spec, meta)
    summary = decisions(records, spec)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, reference=control, records=records, decisions=summary))
    print(summary["comparison"], summary["reliable_induction"], flush=True)


def collect(a, spec, meta, *, grid=None):
    """Score a verified set of trajectory pairs on the same panels and readers."""
    _, probe, panels, before, hashes, control = reference_panels(a, reference_plan())
    require(hashes == spec["panel"], "Panel mismatch")
    sources = {r["parent"]: r for r in controls(a.rescue)}
    small = {k: restore(a.root, a.rescue, v) for k, v in sources.items()}
    records = {}
    for pair in spec["pairs"]:
        key = str(pair["seed"])
        records[key] = evaluate(a.out / key, small[pair["reader"]], meta["records"][key], spec, panels, grid=grid)
        print(key, "scored", flush=True)
    require(_fingerprint(probe) == before, "Reference changed")
    return records, hashes, control


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "rescue", "cache", "probe", "out", "report"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
