"""Deliver ten-source reductions to a held journal. Never register a pilot launch identity."""

from collections import Counter
from math import isfinite

from curriculum5q.allocation import check
from dev_slm.train import telemetry
from dev_slm.train.development import SAVES, digest

from .stream import FIELDS, NAMES

TRACE = "251d0307f79add369d7ff7fb8b2f0bd2237cfbfddfb8c9e9a64830fc0f52f121"
STATS = (*FIELDS, "contrast_batches", "segment_calls", "memory_rows")


def empty():
    return dict(
        update=0,
        windows=dict.fromkeys(NAMES, 0),
        targets=dict.fromkeys(NAMES, 0),
        heads=[0] * 4,
        stats=dict.fromkeys(STATS, 0),
        best=None,
        observations=0,
    )


def validate(row):
    width = row["width"]
    heads = row["heads"]
    stats = row["stats"]
    w = row["windows"]
    t = row["targets"]
    check(set(w) == set(t) == set(NAMES) and set(stats) == set(STATS), "Incomplete reductions")
    check(
        type(row["update"]) is int
        and 1 <= row["update"] <= 3052
        and type(width) is int
        and width in (4, 8)
        and all(type(x) is int and x >= 0 for x in [*w.values(), *t.values(), *heads, *stats.values()]),
        "Invalid counts",
    )
    check(
        sum(w.values()) == 32
        and len(heads) == 4
        and heads == sorted(heads, reverse=True)
        and stats["physical"] == 32768
        and stats["compute_positions"] >= 32768
        and stats["padding"] <= 32640
        and stats["dependent"] == stats["supported"]
        and stats["hits"] <= stats["attempts"]
        and stats["enabled"] <= 32
        and stats["contrast_batches"] <= 32 // width,
        "Batch invariant",
    )
    check(
        sum(t.values()) == heads[0] == 32640 - stats["padding"] - 8 * 95
        and all(w[k] <= t[k] <= w[k] * 1020 for k in NAMES),
        "Head or source drift",
    )
    check(
        w["workshop"] + w["replay"] <= 1 and w["workshop"] <= stats["workshop_segments"] <= 4 * w["workshop"],
        "Replay or workshop drift",
    )


def reduce_row(previous, row, measurement, monitor):
    validate(row)
    u = row["update"]
    check(previous["update"] + 1 == u, "Out-of-order reduction")
    out = dict(previous, update=u, heads=[x + y for x, y in zip(previous["heads"], row["heads"], strict=True)])
    for key in ("targets", "windows", "stats"):
        out[key] = {k: previous[key][k] + v for k, v in row[key].items()}
    if u in SAVES:
        check(isinstance(measurement, dict), "Missing validation")
        telemetry.require_monitor(measurement, monitor)
        value = measurement["vocabulary_loss"]
        check(type(value) in (float, int) and isfinite(value) and value > 0, "Invalid validation")
        out["best"] = min(value, previous["best"] or value)
        out["observations"] += 1
    else:
        check(measurement is None, "Unexpected validation")
    return out


def bind(plan, extra, retained, row, cursor, after):
    """Rebuild what was delivered from controller addresses, independent of the batch counters."""
    u = plan["update"]
    counts = Counter(w["source"] for w in plan["windows"])
    if extra:
        counts["replay"] -= 1
        if not counts["replay"]:
            del counts["replay"]
        counts["workshop"] = 1
    ledger = dict(
        update=u,
        delivered=dict(counts),
        workshop=extra,
        replay=[w["id"] for w in plan["windows"] if w["id"] in retained],
    )
    families = tuple(k for items in extra.values() for k, _ in items)
    check(
        u == row["update"] == after.update == cursor.update + 1
        and row["plan"] == digest(plan)
        and row["ledger"] == digest(ledger)
        and counts == Counter(row["windows"])
        and after.used == cursor.used + families
        and len(families) == row["stats"]["workshop_segments"]
        and sum(w["memory"] for w in plan["windows"]) == row["stats"]["enabled"],
        "Controller and delivery disagree",
    )


def summary(totals):
    result = dict(zip(telemetry.HEADS, totals["heads"], strict=True))
    for k in NAMES:
        result[k] = totals["windows"][k]
        result["positions_" + k] = result[k] * 1024
        result["targets_" + k] = totals["targets"][k]
    result.update(
        accumulated_compute=totals["stats"]["compute_positions"], workshop_families=totals["stats"]["workshop_segments"]
    )
    return result


def record_event(root, state, after, previous, row, monitor, measurement):
    check(after.update == state["update"] == row["update"], "Wrong event boundary")
    totals = reduce_row(previous, row, measurement, monitor)
    check(
        totals["stats"]["workshop_segments"] == len(after.used) and len(set(after.used)) == len(after.used),
        "Workshop history drift",
    )
    metrics = dict(physical=32768, delivery=row, allocator=digest(after.record()), cumulative=digest(totals))
    if state["update"] % 25 == 0 or measurement:
        metrics.update(summary(totals))
    if measurement:
        metrics.update(measurement, relative_change_pct=100 * (measurement["vocabulary_loss"] / totals["best"] - 1))
    telemetry.commit(root, state, "simulation", metrics)
    return totals
