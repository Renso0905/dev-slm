"""Full-schedule synthetic journal and adaptive materialization tests on the compiled image."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from curriculum5q.allocation import Cursor, check
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import ENDS, REVIEWS, SAVES, digest, initial, ticket
from dev_slm.train.scenarios import CASES, advance_plan
from readiness5t.contract import isolated, read
from training5r.ledger import TRACE

from .delivery import prepare
from .image import Image
from .journal import Position, append
from .policy import scope
from .storage import resume, save


def adaptive(corpus, case, expected):
    state = initial()
    cursor = Cursor()
    picks = {}
    samples = []
    after_review = False
    for u in range(1, 3053):
        if u - 1 in ENDS:
            after_review = True
        if after_review and any(
            corpus.allocation.slots[n]["source"] == "replay" and n not in corpus.allocation.retained
            for n in range(32 * u - 31, 32 * u + 1)
        ):
            _, tentative, _, _, d = prepare(corpus, state, cursor)
            samples.append(u)
            after_review = False
        plan = advance_plan(state, case)
        cursor, extra = corpus.allocation.route(plan, cursor)
        if samples and samples[-1] == u:
            check(cursor == tentative and digest(plan) == d["row"]["plan"], "Adaptive plan mismatch")
        picks.update(extra)
    check(
        len(samples) == 4
        and digest(picks) == expected["choices"]
        and samples == expected["samples"]
        and [x["difficulty"] for x in state["skills"]] == expected["levels"],
        "Feedback mismatch",
    )
    return dict(samples=samples, families=len(cursor.used), choices=digest(picks))


def simulate(root, corpus, ck, events, c):
    runtime = rt.setup(ck)
    (root / "journal.jsonl").touch()
    pos = Position()
    pin = save(root, runtime, pos, c, None)
    state = initial()
    stops = []
    check(len(events) == 3052 and digest([x["row"] for x in events]) == TRACE, "Changed delivery")
    for u, d in enumerate(events, 1):
        plan = advance_plan(state, "none")
        check(digest(plan) == d["row"]["plan"], "Plan drift")
        feedback = None
        if u in REVIEWS:
            feedback = dict(**ticket(dict(pos.state, update=u), rt.TENSORS), results={}, retention={})
        validation = None
        if u in SAVES:
            validation = dict(
                monitor=digest(c["monitor"]),
                validation_targets=c["monitor"]["targets"],
                vocabulary_loss=7 + (u % 7) / 10,
            )
        event = dict(
            contract=digest(c),
            previous=pos.chain,
            delivery=d,
            feedback=feedback,
            validation=validation,
            battery=None,
            weights=rt.TENSORS,
            health=dict(width=8, loops=plan["loops"], physical=32768, targets=d["row"]["heads"][0], loss=7),
        )
        pos = append(root, pos, event, corpus.allocation, c)
        runtime[1].set_lr_multiplier(runtime[3].lr_multiplier(u - 1))
        runtime[2].update(runtime[0], step=u - 1)
        if u in SAVES:
            pin = save(root, runtime, pos, c, pin)
            print("saved", u, flush=True)
        if u in (31, 305, 3052):
            with (root / "journal.jsonl").open("ab") as f:
                f.write(b'{"partial":')
            runtime = rt.setup(ck)
            pos = resume(root, runtime, corpus.allocation, c, pin)
            stops.append(u)
    check(runtime[2].num_updates == 610 and pos.totals["windows"] == c["windows"], "Final recovery drift")
    return dict(
        restarts=stops,
        snapshots=len(SAVES),
        journal=pos.chain,
        totals=pos.totals,
        ema=runtime[2].num_updates,
        synthetic_measurements=True,
        optimizer_steps=0,
        contract=digest(c),
    )


if __name__ == "__main__":
    isolated()
    p = argparse.ArgumentParser()
    for k in ("image", "tok", "ck", "stream", "feedback", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    c = dict(scope(), mode="simulation")
    corpus = Image(args.image, args.tok, c["image"])
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        result = simulate(Path(tmp), corpus, args.ck, read(args.stream), c)
    paths = read(args.feedback)["paths"]
    result["adaptive"] = {case: adaptive(corpus, case, paths[case]) for case in CASES}
    check(dict(scope(), mode="simulation") == c, "Implementation drift")
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(result["restarts"], result["journal"])
