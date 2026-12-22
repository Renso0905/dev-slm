"""Evaluate the frozen v6.9 behavioral and paired improvement screens."""

import json
from math import comb, sqrt
from statistics import mean

from .pass_report import require
from .v69_train import ARMS, LAST, START


def passes(row, rule):
    return (
        row["corrected"]["groups"] >= rule["groups_min"]
        and row["aligned"] >= rule["aligned_min"]
        and row["D"] > rule["D_strict_min"]
    )


def paired(wins, losses, rule):
    n = wins + losses
    p = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
    return dict(
        wins=wins,
        losses=losses,
        net=wins - losses,
        p=p,
        improved=wins - losses >= rule["net_wins_min"] and p <= rule["one_sided_exact_max"],
    )


def wilson(k, n):
    """Descriptive 95% binomial interval, ignoring reader clustering."""
    z = 1.959963984540054
    center = k + z * z / 2
    radius = z * sqrt(k * (1 - k / n) + z * z / 4)
    return [round((center + sign * radius) / (n + z * z), 6) for sign in (-1, 1)]


def reliability(counts, rule):
    total = sum(counts.values())
    return dict(
        total=total,
        by_reader=counts,
        wilson95=wilson(total, 12),
        reliable=total >= rule["total_min"] and min(counts.values()) >= rule["per_reader_min"],
    )


def describe(rows, rule):
    return dict(
        passing=sum(passes(r, rule) for r in rows),
        **{k: round(mean(r[k]["groups"] for r in rows), 6) for k in ("corrected", "reversed", "native")},
        **{k: round(mean(r[k] for r in rows), 6) for k in ("aligned", "D")},
    )


def validate(records, spec, *, grid=None):
    if grid is None:
        grid = {"prefix": [START], **dict.fromkeys(ARMS, spec["evaluation"][1:])}
    require(set(records) == {str(p["seed"]) for p in spec["pairs"]}, "Incomplete pairs")
    json.dumps(records, allow_nan=False)
    for pair in records.values():
        require(set(pair) == set(grid), "Missing arm")
        for arm, trace in pair.items():
            ages = grid[arm]
            require(set(trace) == set(map(str, ages)), "Incomplete trace")
            for age, row in trace.items():
                require(("reassigned" in row) == (age == str(LAST)), "Reassignment drift")
                for r in [row] + ([row["reassigned"]] if "reassigned" in row else []):
                    require(
                        0 <= r["aligned"] <= 1
                        and all(0 <= r[k]["groups"] <= 300 for k in ("corrected", "native", "reversed")),
                        "Invalid measurement",
                    )


def decisions(records, spec):
    validate(records, spec)
    rule = spec["behavior"]
    ids = {str(p["seed"]): str(p["reader"]) for p in spec["pairs"]}
    outcomes = {}
    for seed, pair in records.items():
        outcomes[seed] = {arm: all(passes(pair[arm][str(age)], rule) for age in spec["primary"]) for arm in ARMS}
    wins = sum(r["fade"] and not r["control"] for r in outcomes.values())
    losses = sum(r["control"] and not r["fade"] for r in outcomes.values())
    comparison = paired(wins, losses, spec["improvement"])
    arms = {}
    for arm in ARMS:
        counts = {
            reader: sum(outcomes[k][arm] for k, v in ids.items() if v == reader) for reader in sorted(set(ids.values()))
        }
        trace = {
            str(age): describe([pair[arm][str(age)] for pair in records.values()], rule)
            for age in spec["evaluation"][1:]
        }
        extra = describe([pair[arm][str(LAST)]["reassigned"] for pair in records.values()], rule)
        longer = sum(outcomes[k][arm] and passes(pair[arm]["2112"], rule) for k, pair in records.items())
        arms[arm] = dict(
            **reliability(counts, spec["reliability"]), trace=trace, reassigned=extra, three_checkpoints=longer
        )
    return dict(
        outcomes=outcomes,
        arms=arms,
        comparison=comparison,
        reliable_induction=arms["fade"]["reliable"] and comparison["improved"],
    )
