"""Versioned ten-source journal. Recompute the controller and workshop choices during recovery."""

import json
import os
from dataclasses import dataclass, field

from curriculum5q.allocation import Cursor, check
from dev_slm.train.development import ENDS, REVIEWS, apply_review, digest, initial, plan_update, restore
from dev_slm.train.development_runtime import TENSORS
from training5r.ledger import bind, empty, reduce_row

from .delivery import verify_counts


@dataclass
class Position:
    state: dict = field(default_factory=initial)
    cursor: Cursor = field(default_factory=Cursor)
    totals: dict = field(default_factory=empty)
    weights: str = TENSORS
    chain: str = ""
    offset: int = 0

    def record(self):
        return dict(
            state=self.state,
            cursor=self.cursor.record(),
            totals=self.totals,
            weights=self.weights,
            chain=self.chain,
            offset=self.offset,
        )


def encode(event):
    return (json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def transition(previous, event, router, contract):
    check(
        set(event) == {"delivery", "feedback", "battery", "validation", "weights", "health", "contract", "previous"}
        and event["contract"] == digest(contract)
        and event["previous"] == previous.chain,
        "Wrong journal scope",
    )
    state = restore(previous.state)
    plan = plan_update(state)
    u = state["update"]
    cursor, extra = router.route(plan, previous.cursor)
    d = event["delivery"]
    row = d["row"]
    bind(plan, extra, router.retained, row, previous.cursor, cursor)
    verify_counts(row, d["parts"], plan, extra, router)
    totals = reduce_row(previous.totals, row, event["validation"], contract["monitor"])
    w = event["weights"]
    health = event["health"]
    check(
        len(w) == 64
        and not set(w) - set("0123456789abcdef")
        and health["targets"] == row["heads"][0]
        and health["physical"] == 32768
        and health["loops"] == plan["loops"]
        and health["width"] == 8
        and 0 < health["loss"] < float("inf"),
        "Bad forward record",
    )
    live = contract["mode"] == "production"
    if not live:
        check(contract["mode"] in ("frozen", "simulation") and w == TENSORS, "Unexpected weights")
    else:
        check(w != previous.weights and health["gradient_norm"] > 0, "Missing update")
    review = event["feedback"]
    check(
        (review is not None) == (u in REVIEWS) and (event["battery"] is not None) == (live and u in ENDS),
        "Wrong evaluation boundary",
    )
    if review is not None:
        apply_review(state, review, w)
    check(totals["stats"]["workshop_segments"] == len(cursor.used), "Workshop drift")
    if u == 3052:
        check(totals["windows"] == contract["windows"] and totals["observations"] == 36, "Final allocation mismatch")
    return Position(state, cursor, totals, w, digest(event), previous.offset + len(encode(event)))


def append(root, previous, event, router, contract):
    pos = transition(previous, event, router, contract)
    with (root / "journal.jsonl").open("ab") as stream:
        check(stream.tell() == previous.offset, "Unrecovered event tail")
        stream.write(encode(event))
        stream.flush()
        os.fsync(stream.fileno())
    return pos


def replay(root, snapshot, router, contract):
    pos = Position()
    with (root / "journal.jsonl").open("rb") as stream:
        for _ in range(snapshot["state"]["update"]):
            raw = stream.readline()
            event = json.loads(raw)
            check(raw == encode(event), "Journal encoding changed")
            pos = transition(pos, event, router, contract)
    check(digest(pos.record()) == digest(snapshot), "Unpaired journal, controller or allocator")
    return pos
