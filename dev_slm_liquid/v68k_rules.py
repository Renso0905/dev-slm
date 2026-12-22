"""Matched 2 x 2 contrasts. All thresholds use integer ticks at recorded precision."""

from statistics import mean

from .pass_report import require
from .v68j_rules import LATE, passes
from .v68j_train import PAIRS, codes

SCALE = 100_000_000
CARRIERS = ("weights", "moments")
CELLS = codes(2)


def contrast(y, spec):
    require(set(y) == set(CELLS), "Missing WM cell")
    a, b, c, d = (round(y[k] * SCALE) for k in CELLS)
    gap = d - a
    effects = dict(
        weights=(c - a + d - b) / (2 * SCALE),
        moments=(b - a + d - c) / (2 * SCALE),
        interaction=(d - c - b + a) / SCALE,
    )
    row = dict(S=y, gap=gap / SCALE, effects=effects, ratios=None, carrier=None)
    if gap < round(spec["gap_min"] * SCALE):
        return row
    row["ratios"] = {}
    for label, x, z in (("weights", c, b), ("moments", b, c)):
        recovery, removal = x - a, d - z
        row["ratios"][label] = dict(recovery=round(recovery / gap, 8), removal=round(removal / gap, 8))
        if 100 * min(recovery, removal) >= spec["reciprocal_min_pct"] * gap:
            row["carrier"] = label
    return row


def behavior(flags):
    require(set(flags) == set(CELLS), "Missing behavioral cell")
    for i, label in enumerate(CARRIERS):
        if all(flags[k] == (k[i] == "1") for k in CELLS):
            return label
    return None


def count(rows, pct):
    support = {c: sum(r["carrier"] == c for r in rows.values()) for c in CARRIERS}
    carrier = next((k for k, n in support.items() if 100 * n >= pct * len(rows)), None)
    return dict(settings=rows, support=support, carrier=carrier)


def response(rows, width, spec):
    require(set(rows) == set(codes(width + 2)), "Missing response cells")
    matched = {suffix: contrast({wm: rows[wm + suffix] for wm in CELLS}, spec) for suffix in codes(width)}
    effects = {k: round(mean(r["effects"][k] for r in matched.values()), 8) for k in (*CARRIERS, "interaction")}
    return dict(**count(matched, spec["settings_min_pct"]), effects=effects)


def summarize(records, pair, spec):
    window = {k: records[k][str(pair["end"])]["fixed"]["11"] for k in codes(4)}
    late = {}
    observed = {}
    for k in codes(5):
        rows = [records[k][age] for age in LATE]
        late[k] = sum(round(r["fixed"]["11"] * 10_000_000) for r in rows) / 20_000_000
        observed[k] = all(passes(r) for r in rows)
    matched = {}
    for suffix in codes(3):
        flags = {wm: observed[wm + suffix] for wm in CELLS}
        matched[suffix] = dict(passes=flags, carrier=behavior(flags))
    return dict(
        window=response(window, 2, spec),
        late=response(late, 3, spec),
        behavior=count(matched, spec["behavior"]["settings_min_pct"]),
    )


def decisions(stats):
    require(set(stats) == set(PAIRS), "Missing pair")
    result = {}
    for stage in ("window", "late", "behavior"):
        votes = {v[stage]["carrier"] for v in stats.values()}
        result[stage] = votes.pop() if len(votes) == 1 else None
    result["readiness"] = result["late"] if result["late"] == result["behavior"] else None
    return result
