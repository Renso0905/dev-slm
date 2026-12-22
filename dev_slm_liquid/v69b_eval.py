"""Score the early and delayed lookup schedules without support at evaluation."""

import argparse
from pathlib import Path

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v69_eval import collect
from .v69_rules import describe, paired, passes, reliability
from .v69_rules import validate as check_scores
from .v69b_train import ARMS, LAST, LOCK, design, validate


def grid(spec):
    return dict.fromkeys(ARMS, spec["evaluation"])


def classify(trace, spec):
    passed = {age for age in spec["evaluation"] if passes(trace[str(age)], spec["behavior"])}
    sustained = set(spec["primary"]) <= passed
    return dict(
        first=min(passed, default=None),
        acquired=bool(passed.intersection(spec["acquisition"])),
        sustained=sustained,
        three=sustained and 2112 in passed,
    )


def contrasts(outcomes, field):
    wins = losses = 0
    for pair in outcomes.values():
        a, b = (pair[k][field] for k in ARMS)
        wins += b and not a
        losses += a and not b
    return wins, losses


def decisions(records, spec):
    check_scores(records, spec, grid=grid(spec))
    outcomes = {seed: {arm: classify(rows[arm], spec) for arm in ARMS} for seed, rows in records.items()}
    readers = {str(p["seed"]): str(p["reader"]) for p in spec["pairs"]}
    arms = {}
    for arm in ARMS:
        rows = [pair[arm] for pair in outcomes.values()]
        counts = {
            reader: sum(outcomes[k][arm]["sustained"] for k, r in readers.items() if r == reader)
            for reader in sorted(set(readers.values()))
        }
        trace = {
            str(age): describe([pair[arm][str(age)] for pair in records.values()], spec["behavior"])
            for age in spec["evaluation"]
        }
        extra = describe([pair[arm][str(LAST)]["reassigned"] for pair in records.values()], spec["behavior"])
        arms[arm] = dict(
            **reliability(counts, spec["reliability"]),
            trace=trace,
            reassigned=extra,
            acquired=sum(r["acquired"] for r in rows),
            retained=sum(r["acquired"] and r["sustained"] for r in rows),
            first_after_withdrawal=sum(not r["acquired"] and r["first"] is not None for r in rows),
            three_checkpoints=sum(r["three"] for r in rows),
        )
    comparison = paired(*contrasts(outcomes, "sustained"), spec["improvement"])
    gains, losses = contrasts(outcomes, "acquired")
    return dict(
        outcomes=outcomes,
        arms=arms,
        acquisition=dict(early_only=gains, delayed_only=losses),
        comparison=comparison,
        reliable_improvement=arms["early"]["reliable"] and comparison["improved"],
    )


def run(a):
    spec = design()
    meta = read(a.out / "verified.json")
    require(
        not a.report.exists()
        and read(a.out / "plan.json") == spec
        and meta["plan_sha256"] == LOCK
        and set(meta["records"]) == {str(p["seed"]) for p in spec["pairs"]},
        "Incomplete training or wrong output",
    )
    for p in spec["pairs"]:
        validate(p, meta["records"][str(p["seed"])], spec)
    records, hashes, control = collect(a, spec, meta, grid=grid(spec))
    summary = decisions(records, spec)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, reference=control, records=records, decisions=summary))
    print(summary["comparison"], summary["reliable_improvement"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "rescue", "cache", "probe", "out", "report"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
