"""Check adaptive delivery and aggregate per-skill measurements without learner feedback."""

import argparse
import json
from collections import Counter
from pathlib import Path

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from dev_slm.train.development import ENDS, REVIEWS, SKILLS, digest, initial, selected
from dev_slm.train.scenarios import CASES, advance_plan

from .ledger import bind, validate
from .stream import prepare, reference


def observe_review(state):
    u = state["update"]
    report = {}
    for idx in selected(u):
        skill = state["skills"][idx]
        latest = skill["history"][-1]
        check(latest["update"] == u, "Stale skill report")
        report[SKILLS[idx]] = dict(
            level=skill["difficulty"],
            reason=skill["reason"],
            eligible=latest["eligible"],
            drop_pp=latest["retention_drop_pp"],
            names=[latest["names"]["complete"], latest["names"]["families"]],
            wording=[latest["wording"]["complete"], latest["wording"]["families"]],
            cumulative_lessons=sum(skill["exposures"].values()),
        )
    return report


def probe(corpus, case):
    state = initial()
    cursor = Cursor()
    choices = {}
    reasons = Counter()
    changes = []
    phase = []
    blocked = 0
    samples = []
    wanted = set()
    for u in range(1, 3053):
        sample = None
        if u - 1 in ENDS:
            wanted.add("workshop")
        if wanted and any(
            corpus.base.slots[n]["source"] == "replay" and n not in corpus.allocation.retained
            for n in range(u * 32 - 31, u * 32 + 1)
        ):
            raw, pin = corpus.snapshot(state, cursor)
            restored = corpus.resume(state, json.loads(json.dumps(raw)), pin)
            _, tentative, _, _, sample, _ = prepare(corpus, state, restored, 4)
            validate(sample)
            wanted.clear()
            samples.append(u)
        plan = advance_plan(state, case)
        nxt, extra = corpus.allocation.route(plan, cursor)
        if sample:
            check(tentative == nxt, "Adaptive continuation")
            bind(plan, extra, corpus.allocation.retained, sample, cursor, nxt)
        cursor = nxt
        choices.update(extra)
        if u in REVIEWS:
            evidence = observe_review(state)
            for k, m in evidence.items():
                reasons[m["reason"]] += 1
                if m["reason"] == "advance_one_level":
                    check(m["eligible"] and (m["drop_pp"] is None or m["drop_pp"] <= 5), "Invalid advance")
                    changes.append([u, k, m["level"], m["cumulative_lessons"]])
            blocked += int(any(v["drop_pp"] is not None and v["drop_pp"] > 5 for v in evidence.values()))
            if u in ENDS:
                phase.append(dict(update=u, skills=evidence))
    parent = reference()["paths"][case]
    check(
        digest(choices) == parent["selection"]
        and state["delivered"] == parent["delivered"]
        and len(cursor.used) == parent["observations"]
        and len(samples) == 4,
        "5Q choice mismatch",
    )
    if case in ("none", "miss", "alternating", "provisional"):
        check(not changes, "Unwarranted promotion")
    if case == "pass":
        check(all(x["difficulty"] == 2 for x in state["skills"]), "Missing progression")
    if case == "regression":
        check(blocked and changes, "Retention path absent")
    return dict(
        samples=samples,
        choices=digest(choices),
        reasons=reasons,
        changes=changes,
        blocked=blocked,
        delivered=state["delivered"],
        levels=[x["difficulty"] for x in state["skills"]],
        phases=phase,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "workshop", "tok", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    corpus = Curriculum(args.index, args.workshop, args.tok)
    paths = {}
    for case in CASES:
        paths[case] = probe(corpus, case)
        print(case, len(paths[case]["changes"]), paths[case]["blocked"], flush=True)
    with args.out.open("x") as f:
        json.dump(dict(paths=paths, optimizer_steps=0, synthetic_feedback=True), f, sort_keys=True)
