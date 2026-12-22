"""Prespecified replay contrasts. Each shared window contributes only once."""

from .pass_report import require
from .v68j_train import PAIRS, codes

LATE = ("2208", "2304")
FACTORS = ("entry", "new", "review", "follow")


def passes(row):
    return row["corrected"]["groups"] >= 35 and row["aligned"] >= 0.8 and row["D"] > 0


def metrics(row):
    d = row["fixed"]
    return dict(
        S=d["11"], J=round(d["11"] - d["01"] - d["10"] + d["00"], 7), gain=round(d["11"] - d["00"], 7), D=row["D"]
    )


def mean(rows):
    return {k: round(sum(r[k] for r in rows) / len(rows), 8) for k in rows[0]}


def contrast(rows, index):
    require(set(rows) == set(codes(len(next(iter(rows))))) and len(rows) in (8, 16), "Incomplete contrasts")
    differences = {}
    for k, v in rows.items():
        if k[index] == "1":
            continue
        other = rows[k[:index] + "1" + k[index + 1 :]]
        differences[k] = {m: round(other[m] - v[m], 8) for m in v}
    # Integer ticks preserve the exact sign and half-unit comparisons for two-age means.
    vals = [round(r["S"] * 1e8) for r in differences.values()]
    n = len(vals)
    pos = sum(v > 0 for v in vals)
    neg = sum(v < 0 for v in vals)
    direction = 0
    if sum(vals) >= n * 50_000_000 and 4 * pos >= 3 * n:
        direction = 1
    if sum(vals) <= -n * 50_000_000 and 4 * neg >= 3 * n:
        direction = -1
    return dict(
        raw=differences,
        mean=mean(list(differences.values())),
        positive=pos,
        negative=neg,
        tied=n - pos - neg,
        direction=direction,
    )


def summarize(pair, records):
    require(set(records) == {k for n in (1, 3, 4) for k in codes(n)}, "Incomplete observations")
    end = {k: records[k][str(pair["end"])] for k in codes(3)}
    late = {k: [records[k][t] for t in LATE] for k in codes(4)}
    states = {
        "window": {k: metrics(r) for k, r in end.items()},
        "late": {k: mean([metrics(r) for r in rows]) for k, rows in late.items()},
    }
    outcomes = {}
    for k, rows in late.items():
        start = passes(end[k[:3]])
        finish = all(passes(r) for r in rows)
        outcomes[k] = dict(
            window=start, late=finish, transition=(("absent", "gained"), ("lost", "retained"))[start][finish]
        )
    effects = {
        age: {name: contrast(rows, i) for i, name in enumerate(FACTORS[: len(next(iter(rows)))])}
        for age, rows in states.items()
    }
    return dict(states=states, outcomes=outcomes, effects=effects)


def decisions(results):
    require(set(results) == set(PAIRS), "Missing replay pair")
    decisions = {}
    for age, n in (("window", 3), ("late", 4)):
        decisions[age] = {}
        for name in FACTORS[:n]:
            dirs = {r["effects"][age][name]["direction"] for r in results.values()}
            decisions[age][name] = dirs.pop() if len(dirs) == 1 else 0
    decisions["retained"] = [k for k, v in decisions["window"].items() if v and decisions["late"][k] == v]
    return decisions
