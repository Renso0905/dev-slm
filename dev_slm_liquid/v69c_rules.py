"""Predeclared block-level comparison of the v6.9C schedule effects."""

from math import comb

from .pass_report import require
from .v69_rules import describe, validate, wilson
from .v69b_eval import classify, grid
from .v69b_train import ARMS, LAST
from .v69c_train import pairs


def lineage_spec(spec, reader):
    rows = [next(p for p in pairs(block) if str(p["reader"]) == reader) for block in spec["blocks"]]
    return dict(spec, pairs=rows)


def reversal(deltas, rule):
    """One sign per matched block, with separate net-win requirements for each lineage."""
    early, delayed = str(rule["early"]), str(rule["delayed"])
    net_early = sum(row[early] for row in deltas.values())
    net_delayed = -sum(row[delayed] for row in deltas.values())
    contrast = {k: row[early] - row[delayed] for k, row in deltas.items()}
    vals = list(contrast.values())
    pos = sum(v > 0 for v in vals)
    neg = sum(v < 0 for v in vals)
    n = pos + neg
    p = sum(comb(n, i) for i in range(pos, n + 1)) / 2**n
    margins = min(net_early, net_delayed) >= rule["net_min_each"]
    significant = p <= rule["one_sided_exact_max"]
    return dict(
        net_early=net_early,
        net_delayed=net_delayed,
        contrast=contrast,
        positive=pos,
        negative=neg,
        ties=len(vals) - n,
        full=vals.count(2),
        opposite=vals.count(-2),
        p=p,
        margins=margins,
        directional=significant,
        replicated=margins and significant,
    )


def summary(records, rows, spec):
    result = {}
    for arm in ARMS:
        outcomes = [row[arm] for row in rows.values()]
        total = sum(v["sustained"] for v in outcomes)
        trace = {
            str(t): describe([p[arm][str(t)] for p in records.values()], spec["behavior"]) for t in spec["evaluation"]
        }
        extra = describe([p[arm][str(LAST)]["reassigned"] for p in records.values()], spec["behavior"])
        result[arm] = dict(
            total=total,
            wilson95=wilson(total, len(rows)),
            trace=trace,
            reassigned=extra,
            acquired=sum(r["acquired"] for r in outcomes),
            retained=sum(r["acquired"] and r["sustained"] for r in outcomes),
            first_after_withdrawal=sum(not r["acquired"] and r["first"] is not None for r in outcomes),
            three_checkpoints=sum(r["three"] for r in outcomes),
        )
    flags = [(p["delayed"]["sustained"], p["early"]["sustained"]) for p in rows.values()]
    result["paired"] = dict(
        delayed_only=flags.count((True, False)),
        early_only=flags.count((False, True)),
        both=flags.count((True, True)),
        neither=flags.count((False, False)),
    )
    return result


def policies(outcomes, spec):
    rule = spec["reliability"]
    choices = spec["policy"]
    plans = {k: dict.fromkeys(choices, k) for k in ARMS}
    plans["by_lineage"] = choices
    results = {}
    for key, plan in plans.items():
        counts = {r: sum(v[arm]["sustained"] for v in outcomes[r].values()) for r, arm in plan.items()}
        blocks = {
            str(b["seed"]): sum(outcomes[r][str(b["seed"])][arm]["sustained"] for r, arm in plan.items())
            for b in spec["blocks"]
        }
        total = sum(counts.values())
        results[key] = dict(
            total=total,
            by_reader=counts,
            by_block=blocks,
            reliable=total >= rule["total_min"] and min(counts.values()) >= rule["per_reader_min"],
        )
    for arm in ARMS:
        diffs = [v - results[arm]["by_block"][k] for k, v in results["by_lineage"]["by_block"].items()]
        results["by_lineage"]["versus_" + arm] = dict(
            better=sum(d > 0 for d in diffs), tied=diffs.count(0), worse=sum(d < 0 for d in diffs)
        )
    return results


def decisions(records, spec):
    require(set(records) == set(map(str, spec["readers"])), "Missing lineage")
    outcomes, stats = {}, {}
    deltas = {str(b["seed"]): {} for b in spec["blocks"]}
    for reader, rows in records.items():
        validate(rows, lineage_spec(spec, reader), grid=grid(spec))
        data = {k: {arm: classify(trace, spec) for arm, trace in row.items()} for k, row in rows.items()}
        outcomes[reader] = data
        stats[reader] = summary(rows, data, spec)
        for seed, p in data.items():
            deltas[seed][reader] = p["early"]["sustained"] - p["delayed"]["sustained"]
    return dict(
        outcomes=outcomes,
        stats=stats,
        deltas=deltas,
        reversal=reversal(deltas, spec["reversal"]),
        policies=policies(outcomes, spec),
    )
