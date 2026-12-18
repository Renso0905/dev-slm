"""Continuation review records. The original journal remains authoritative for prior events."""

import os

from curriculum5q.allocation import check
from dev_slm.train.development import ENDS, REVIEWS, apply_review, digest, plan_update, restore
from readout_budget import apply_bounded
from release5u.delivery import verify_counts
from release5u.journal import Position, encode
from release5u.journal import transition as original_transition
from training5r.ledger import bind, reduce_row, validate


def review_totals(previous, row, measurement, monitor):
    """Retain full allocation accounting without creating synthetic language scores."""
    if row["update"] == ENDS[-1]:
        return reduce_row(previous, row, measurement, monitor)
    check(measurement is None, "Unexpected intermediate language validation")
    validate(row)
    check(previous["update"] + 1 == row["update"], "Out-of-order reduction")
    totals = dict(previous, update=row["update"])
    totals["heads"] = [x + y for x, y in zip(previous["heads"], row["heads"], strict=True)]
    for key in ("targets", "windows", "stats"):
        totals[key] = {k: previous[key][k] + v for k, v in row[key].items()}
    return totals


def transition(previous, event, router, contract):
    """Only review dates need different validation, feedback and final accounting."""
    u = previous.cursor.update + 1
    if u not in REVIEWS:
        return original_transition(previous, event, router, contract)
    final = u == ENDS[-1]
    check(
        set(event) == {"delivery", "feedback", "battery", "validation", "weights", "health", "contract", "previous"}
        and event["contract"] == digest(contract)
        and event["previous"] == previous.chain
        and contract["mode"] == "production",
        "Wrong journal scope",
    )
    check(
        event["feedback"] is not None
        and (event["battery"] is not None) == final
        and (event["validation"] is not None) == final,
        "Wrong evaluation boundary",
    )
    state = restore(previous.state)
    plan = plan_update(state)
    check(plan["update"] == u, "Cursor drift")
    cursor, extra = router.route(plan, previous.cursor)
    delivery = event["delivery"]
    row = delivery["row"]
    bind(plan, extra, router.retained, row, previous.cursor, cursor)
    verify_counts(row, delivery["parts"], plan, extra, router)
    totals = review_totals(previous.totals, row, event["validation"], contract["monitor"])
    weights, health = event["weights"], event["health"]
    check(
        len(weights) == 64
        and not set(weights) - set("0123456789abcdef")
        and weights != previous.weights
        and health["gradient_norm"] > 0
        and health["targets"] == row["heads"][0]
        and health["physical"] == 32768
        and health["loops"] == plan["loops"]
        and health["width"] == 8
        and 0 < health["loss"] < float("inf"),
        "Bad forward record",
    )
    if final:
        apply_review(state, event["feedback"], weights)
        # The pilot already measured 31. Migrated runs also measured 100, 200, 300 and 305.
        check(
            totals["windows"] == contract["windows"] and totals["observations"] in (2, 6), "Final allocation mismatch"
        )
    else:
        apply_bounded(state, event["feedback"], weights)
    check(totals["stats"]["workshop_segments"] == len(cursor.used), "Workshop drift")
    return Position(state, cursor, totals, weights, digest(event), previous.offset + len(encode(event)))


def append(root, previous, event, router, contract):
    pos = transition(previous, event, router, contract)
    with (root / "journal.jsonl").open("ab") as stream:
        check(stream.tell() == previous.offset, "Unrecovered event tail")
        stream.write(encode(event))
        stream.flush()
        os.fsync(stream.fileno())
    return pos
