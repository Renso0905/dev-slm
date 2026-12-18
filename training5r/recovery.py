"""Replay the actual 5Q delivery reductions, using invented validation losses and zero training steps."""

import argparse
import json
import tempfile
from pathlib import Path

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from curriculum5q.report import read
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import ENDS, SAVES, Pilot, digest, initial
from dev_slm.train.scenarios import advance_plan

from .checkpoint import resume, save
from .ledger import TRACE, bind, empty, record_event, reduce_row, summary
from .stream import PARENT, reference

INTERRUPTIONS = (1, 4, 27, 33, 99, 306, 2442, 2443, 3051)


def replay_events(root, monitor, rows, state, cursor):
    total = empty()
    u = state["update"]
    if u == 0:
        return total
    with (root / "events.jsonl").open(encoding="utf8") as events:
        for i in range(1, u + 1):
            event = json.loads(next(events))
            metrics = event["metrics"]
            check(event["update"] == i and metrics["delivery"] == rows[i - 1], "Uncommitted delivery")
            measurement = metrics if i in SAVES else None
            total = reduce_row(total, metrics["delivery"], measurement, monitor)
            check(digest(total) == metrics["cumulative"], "Cumulative drift")
            if i % 25 == 0 or measurement:
                check(all(metrics[k] == v for k, v in summary(total).items()), "Source summary drift")
            if measurement:
                check(
                    metrics["relative_change_pct"] == 100 * (metrics["vocabulary_loss"] / total["best"] - 1),
                    "Best drift",
                )
            else:
                check(not {"vocabulary_loss", "validation_targets", "monitor"} & metrics.keys(), "Validation drift")
    check(metrics["allocator"] == digest(cursor.record()), "Wrong family cursor")
    return total


def recover(root, corpus, stream, ck):
    rows = stream["rows"]
    ref = reference()
    check(
        stream["parent"] == PARENT
        and len(rows) == 3052
        and stream["trace"] == TRACE == digest(rows)
        and corpus.allocation.fingerprint == ref["manifest"]["allocation"]
        and corpus.monitor == ref["rehearsal"]["monitor"],
        "Wrong 5Q trace",
    )
    contract = dict(
        phase6="hold",
        kind="delivery_only",
        training_authorized=False,
        pilot=Pilot().identity,
        allocation=corpus.allocation.fingerprint,
        monitor=corpus.monitor,
        parent=PARENT,
        trace=TRACE,
        initial=rt.INITIAL,
    )
    telemetry.start(root, "simulation")
    state = initial()
    cursor = Cursor()
    total = empty()
    runtime = rt.setup(ck)
    stops = []
    phases = []
    pins = []
    for u in range(3053):
        if u:
            row = rows[u - 1]
            plan = advance_plan(state, "none")
            after, extra = corpus.allocation.route(plan, cursor)
            bind(plan, extra, corpus.allocation.retained, row, cursor, after)
            measurement = None
            if u in SAVES:
                measurement = dict(
                    vocabulary_loss=7 + (u % 7) / 10,
                    validation_targets=corpus.monitor["targets"],
                    monitor=digest(corpus.monitor),
                    synthetic_validation=True,
                )
            total = record_event(root, state, after, total, row, corpus.monitor, measurement)
            cursor = after
            # Only schedule bookkeeping on the unchanged CPU model. The optimizer remains empty.
            model, opt, ema, schedule = runtime
            opt.set_lr_multiplier(schedule.lr_multiplier(u - 1))
            ema.update(model, step=u - 1)
            if u in ENDS:
                phases.append(
                    dict(update=u, totals=total, delivered=state["delivered"].copy(), depths=state["depths"].copy())
                )
        if u not in SAVES and u not in INTERRUPTIONS:
            continue
        data, pair = corpus.snapshot(state, cursor)
        counters = dict(update=u, slots={}, weights=rt.TENSORS, totals=total, snapshot=data, pair=pair)
        pin = save(root, runtime, state, counters, contract)
        pins.append((root / (pin + ".pt")).stat().st_size)
        if u in INTERRUPTIONS:
            with (root / "events.jsonl").open("ab") as f:
                f.write(b'{"unfinished":')
            (root / "pending.tmp").write_bytes(b"partial")
        runtime = rt.setup(ck)

        def verify(s, c):
            recovered = corpus.resume(s, c["snapshot"], c["pair"])
            check(
                c["totals"] == total
                and c["weights"] == rt.TENSORS
                and not c["slots"]
                and s == state
                and recovered == cursor,
                "Damaged recovery pair",
            )
            if u in ENDS or u in INTERRUPTIONS:
                check(replay_events(root, corpus.monitor, rows, s, recovered) == total, "Reduction replay drift")

        state, restored = resume(root, runtime, contract, pin, verify)
        cursor = corpus.resume(state, restored["snapshot"], restored["pair"])
        total = restored["totals"]
        if u in INTERRUPTIONS:
            check((root / "events.jsonl").read_bytes().endswith(b"\n"), "Torn event")
        if u:
            stops.append(u)
        print("recovered", u, flush=True)
    check(
        total["windows"] == ref["loader"]["sources"]
        and total["heads"] == [ref["accounting"]["total"][f"head{i}"] for i in range(1, 5)]
        and len(cursor.used) == 3324
        and total["observations"] == 36,
        "Totals",
    )
    return dict(
        contract=contract,
        totals=total,
        phases=phases,
        restarts=stops,
        interruptions=INTERRUPTIONS,
        journal_bytes=(root / "events.jsonl").stat().st_size,
        checkpoint_bytes=pins,
        ema_updates=runtime[2].num_updates,
        optimizer_steps=0,
        synthetic_validation=True,
        synthetic_feedback="none",
        head=state["journal"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "workshop", "tokenizer", "ck", "folder"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    corpus = Curriculum(args.index, args.workshop, args.tokenizer)
    with tempfile.TemporaryDirectory(dir=args.folder) as tmp:
        result = recover(Path(tmp), corpus, read(args.folder / "stream.json"), args.ck)
    with (args.folder / "recovery.json").open("x") as out:
        json.dump(result, out, sort_keys=True)
