"""Evaluate all matched lineages after training without the temporary lookup."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v69_eval import collect
from .v69b_eval import grid
from .v69c_rules import decisions, lineage_spec
from .v69c_train import LOCK, design, validate


def score_reader(a, reader, nodes):
    spec = lineage_spec(design(), reader)
    local = argparse.Namespace(**vars(a))
    local.out = a.out / reader
    rows, hashes, reference = collect(local, spec, dict(records=nodes), grid=grid(spec))
    print(reader, "verified all scores", flush=True)
    return rows, hashes, reference


def run(a):
    spec = design()
    meta = read(a.out / "verified.json")
    require(
        not a.report.exists()
        and read(a.out / "plan.json") == spec
        and meta["plan_sha256"] == LOCK
        and set(meta["records"]) == {str(b["seed"]) for b in spec["blocks"]},
        "Incomplete replay or wrong output",
    )
    for block in spec["blocks"]:
        validate(block, meta["records"][str(block["seed"])], spec)
    reference = read(Path("reports/bi_liquid_v69b.json"))["reference"]
    records = {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
        jobs = {}
        for r in map(str, spec["readers"]):
            nodes = {k: rows[r] for k, rows in meta["records"].items()}
            jobs[r] = pool.submit(score_reader, a, r, nodes)
        for r, job in jobs.items():
            records[r], hashes, control = job.result()
            require(hashes == spec["panel"] and control == reference, "Reference drift")
    result = decisions(records, spec)
    save(a.report, dict(plan_sha256=LOCK, panel=spec["panel"], reference=reference, records=records, decisions=result))
    print(result["reversal"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "rescue", "cache", "probe", "out", "report"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
