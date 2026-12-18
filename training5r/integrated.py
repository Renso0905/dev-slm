"""Join real delivery, the trainer's frozen loss path, the journal and recovery. No optimizer step."""

import argparse
import json
import tempfile
from pathlib import Path

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from curriculum5q.report import read
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import REVIEWS, Pilot, apply_review, digest, initial, ticket

from .checkpoint import resume, save
from .kernel import accumulate
from .ledger import TRACE, bind, empty, record_event, validate
from .recovery import replay_events
from .stream import PARENT, prepare, reference


def stage(corpus, runtime, state, cursor, width):
    """Use the same prepared objects for delivery accounting and the actual model forward."""
    model, opt, ema, schedule = runtime
    check(
        rt._fingerprint(model) == rt.TENSORS and not opt.adamw.state and not opt.muon.state,
        "Held initialization required",
    )
    before = digest(state)
    new, nxt, plan, batches, row, seconds = prepare(corpus, state, cursor, width)
    after, extra = corpus.allocation.route(plan, cursor)
    check(after == nxt, "Allocator drift")
    bind(plan, extra, corpus.allocation.retained, row, cursor, nxt)
    validate(row)
    health = accumulate(model, batches, plan["loops"])
    check(
        health["targets"] == row["heads"][0]
        and digest(state) == before
        and rt._fingerprint(model) == rt.TENSORS
        and all(p.grad is None for p in model.parameters()),
        "Changed held state",
    )
    u = plan["update"]
    if u in REVIEWS:
        apply_review(new, dict(**ticket(new, "fixture"), results={}, retention={}), "fixture")
    measurement = None
    if plan["save"]:
        loss, n = rt.ordinary(model, corpus.tok, corpus)
        measurement = dict(vocabulary_loss=loss, validation_targets=n, monitor=digest(corpus.monitor))
    return new, nxt, row, measurement, health, seconds


def rehearse(corpus, ck, rows, root):
    check(
        digest(rows) == TRACE and corpus.allocation.fingerprint == reference()["manifest"]["allocation"], "Wrong trace"
    )
    contract = dict(
        kind="delivery_only",
        phase6="hold",
        training_authorized=False,
        pilot=Pilot().identity,
        allocation=corpus.allocation.fingerprint,
        monitor=corpus.monitor,
        parent=PARENT,
        trace=TRACE,
        initial=rt.INITIAL,
    )
    telemetry.start(root, "simulation")
    runtime = rt.setup(ck, "cuda")
    state, cursor, totals = initial(), Cursor(), empty()
    history = []
    pin = ""
    for u in range(1, 8):
        if u == 5:
            # A speculative forward completes but its journal append tears before publication.
            discarded = stage(corpus, runtime, state, cursor, 8)
            with (root / "events.jsonl").open("ab") as f:
                f.write(b'{"update":5')
            runtime = rt.setup(ck, "cuda")

            def verify(s, c):
                restored = corpus.resume(s, c["snapshot"], c["pair"])
                check(
                    restored == cursor
                    and c["totals"] == replay_events(root, corpus.monitor, history, s, restored)
                    and c["weights"] == rt.TENSORS
                    and not c["slots"],
                    "Incorrect recovery",
                )

            state, restored = resume(root, runtime, contract, pin, verify)
            cursor = corpus.resume(state, restored["snapshot"], restored["pair"])
            totals = restored["totals"]
        new, nxt, row, measurement, health, elapsed = stage(corpus, runtime, state, cursor, 8)
        check(row == rows[u - 1], "Schedule changed")
        if u == 5:
            check(
                discarded[:4] == (new, nxt, row, measurement) and discarded[4]["loss"] == health["loss"],
                "Discarded batch did not replay",
            )
        row["frozen"] = health
        row["load_seconds"] = elapsed
        totals = record_event(root, new, nxt, totals, row, corpus.monitor, measurement)
        history.append(row)
        state, cursor = new, nxt
        if u == 4:
            runtime[1].set_lr_multiplier(runtime[3].lr_multiplier(u - 1))
            data, pair = corpus.snapshot(state, cursor)
            counters = dict(update=u, slots={}, weights=rt.TENSORS, totals=totals, snapshot=data, pair=pair)
            pin = save(root, runtime, state, counters, contract)
        print("frozen", u, health["loss"], flush=True)
    check(
        min(totals["windows"].values()) > 0 and totals == replay_events(root, corpus.monitor, history, state, cursor),
        "Missing sources",
    )
    return dict(
        optimizer_steps=0, weights=rt._fingerprint(runtime[0]), discarded=5, replayed=5, totals=totals, history=history
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("index", "workshop", "tok", "ck", "folder"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    corpus = Curriculum(args.index, args.workshop, args.tok)
    rows = read(args.folder / "stream.json")["rows"]
    with tempfile.TemporaryDirectory(dir=args.folder) as tmp:
        result = rehearse(corpus, args.ck, rows, Path(tmp))
    with (args.folder / "integrated.json").open("x") as out:
        json.dump(result, out, sort_keys=True)
