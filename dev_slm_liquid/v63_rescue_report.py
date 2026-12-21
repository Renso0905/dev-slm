"""Validate complete paired matcher runs and report the emergence and retention gates."""

import argparse
from pathlib import Path
from statistics import mean

from .balance_report import LIVE
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_matcher import ARMS, LENGTHS, TARGETS
from .v63_rescue import EVERY, PIN, assignments


def retained(formats, balanced):
    return formats > 0.40 and balanced > 0.40


def compact(row, lineage, seed, arm, pin):
    parent = pin["parents"][str(lineage)]
    paired = parent["paired"][str(seed)]
    require((row["parent"], row["seed"], row["arm"]) == (lineage, seed, arm), "Wrong assignment")
    require(row["paired"] == paired["start"] and row["streams"] == paired["streams"], "Pair drift")
    require(row["before"] == row["after"] == LIVE and row["targets"] == TARGETS, "Memory or budget drift")
    require(tuple(row["stages"]) == tuple(LENGTHS), "Missing stage")
    require(abs(row["step_zero"]["match"] - parent["cross"][str(seed)]["match"]) < 1e-6, "Initial attention drift")
    seen = {row["initial"]}
    stages = {}
    crosses = []
    offset = 0
    for stage, length in LENGTHS.items():
        data = row["stages"][stage]
        trace = data["traces"]
        require([x["step"] for x in trace] == list(range(offset + EVERY, offset + length + 1, EVERY)), "Missing probe")
        offset += length
        require(data["fingerprint"] not in seen, "Unchanged weights")
        seen.add(data["fingerprint"])
        for x in trace:
            require(0 <= x["match"] <= 1 and x["match_scale"] >= 6, "Invalid match")
            require(arm == "temperature" or x["match_scale"] == 6, "Fixed scale changed")
            if x["match"] > 0.40:
                crosses.append(x["step"])
        stages[stage] = dict(
            end=trace[-1],
            fingerprint=data["fingerprint"],
            seconds=data["seconds"],
            peak_bytes=data["peak_bytes"],
            mass=[x["match"] for x in trace],
        )
    score = row["score"]
    orders = score["followup"]["solved"]
    require(len(orders) == 8 and all(set(x) <= set(range(12)) for x in [*orders, score["solved"]]), "Bad group panel")
    require(set(score["exact"]) <= set(score["solved"]) and 0 <= score["wheels"] <= 144, "Invalid scores")
    return dict(
        parent=lineage,
        seed=seed,
        initial=row["initial"],
        paired=row["paired"],
        stages=stages,
        first_above_40=min(crosses, default=None),
        retained=retained(stages["formats"]["end"]["match"], stages["balanced"]["end"]["match"]),
        before=row["before"],
        after=row["after"],
        score=score,
    )


def aggregate(rows):
    return dict(
        retained=sum(r["retained"] for r in rows),
        groups=sum(len(r["score"]["solved"]) for r in rows),
        reorders=sum(sum(map(len, r["score"]["followup"]["solved"])) for r in rows),
        wheels=sum(r["score"]["wheels"] for r in rows),
        story_hits=sum(r["score"]["followup"]["fresh"]["correct"] for r in rows),
        story_nll=mean(r["score"]["followup"]["fresh"]["nll"] for r in rows),
    )


def report(folder):
    pin = read(PIN)
    records = {arm: [] for arm in ARMS}
    for parent, seed, arms in assignments():
        for arm in arms:
            row = read(folder / f"{seed}.{arm}" / "result.json")
            records[arm].append(compact(row, parent, seed, arm, pin))
    totals = {arm: aggregate(rows) for arm, rows in records.items()}
    control = totals["control"]
    for arm, stats in totals.items():
        stats["all_six"] = stats["retained"] == 6
        stats["reasoning_retained"] = all(stats[k] >= control[k] for k in ("groups", "reorders"))
        print(arm, stats, flush=True)
    return dict(
        targets_per_fit=TARGETS, total_targets=TARGETS * sum(map(len, records.values())), totals=totals, records=records
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    save(a.dest, report(a.folder))
