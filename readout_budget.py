"""Time-bounded, decision-only reviews for the unified readout continuation."""

from collections import deque
from time import monotonic

from curriculum5q.allocation import check
from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases, needs_baseline, variant
from dev_slm.eval.generalization import trial
from dev_slm.train.development import (
    ENDS,
    RETENTION_N,
    SCREEN_N,
    SKILLS,
    apply_review,
    checked,
    flagged,
    seed,
    selected,
)

FAMILIES = 64
REQUIRED = {"names": 52, "wording": 45}


def seconds(update):
    if update == ENDS[-1]:
        return None
    return 900 if update in ENDS else 300


def impossible(key, pair):
    """Best attainable count, even if every remaining family succeeds."""
    hits, tested = pair
    return hits + FAMILIES - tested < REQUIRED[key]


def _sample(tok, address, i, level, size, pair, style=0, threshold=None):
    """Yield one prompt at a time. Only fully decided families enter the counts."""
    generator = WorldGenerator(address, "development")
    for j in range(size):
        group = list(cases(generator, (j + address) % 4, j, i, level, tok))
        check(group, "Empty complete set")
        if i == 12:
            check(len(group) == len({p.family for p in group}) == 2, "Incomplete operator orders")
        for probe in group:
            correct = yield variant(probe, style, level)
            if not correct:
                break
        else:
            pair[0] += 1
        pair[1] += 1
        if threshold and impossible(threshold, pair):
            return False
    return True


def _separate(tok, address, i, level, stream, pair, size):
    key = seed(address, i, level, "retention", stream)
    yield from _sample(tok, key, i, level, size, pair)


def _skill(tok, address, state, i, result):
    level = result["difficulty"]
    fresh = seed(address, i, "fresh")
    for style, key in enumerate(("names", "wording")):
        if not (yield from _sample(tok, fresh, i, level, FAMILIES, result[key], style, key)):
            return
    if needs_baseline(state, i):
        result["baseline"] = [0, 0]
        yield from _separate(tok, address, i, level, "baseline", result["baseline"], RETENTION_N)


def _retention(tok, address, i, baseline, result):
    level = baseline["difficulty"]
    score = baseline["score"]
    check(score["families"] == RETENTION_N, "Uncalibrated live baseline")
    yield from _separate(tok, address, i, level, "screen", result["screen"], SCREEN_N)
    if flagged([score["complete"], RETENTION_N], result["screen"]):
        result["extra"] = [0, 0]
        yield from _separate(tok, address, i, level, "extra", result["extra"], RETENTION_N - SCREEN_N)


def collect(reader, state, ticket, start):
    """One wall clock for all probes including retention, expansion and new baselines."""
    limit = seconds(state["update"])
    check(limit is not None, "Final assessment must be comprehensive")
    deadline = start + limit
    results, retention = {}, {}
    tasks = deque()
    address = ticket["seed"]
    for i in selected(state["update"]):
        name = SKILLS[i]
        results[name] = dict(difficulty=state["skills"][i]["difficulty"], names=[0, 0], wording=[0, 0])
        tasks.append((name, _skill(reader.tokenizer, address, state, i, results[name]), None))
    for i, skill in enumerate(state["skills"]):
        for base in skill["baselines"]:
            tag = f"{i}/{base['difficulty']}"
            retention[tag] = dict(screen=[0, 0])
            tasks.append((tag, _retention(reader.tokenizer, address, i, base, retention[tag]), None))

    # Round-robin, one free response per turn. Never abandon a GPU call in flight.
    responses = 0
    while tasks and monotonic() < deadline:
        name, task, probe = tasks.popleft()
        if probe is None:
            probe = next(task)
        if monotonic() >= deadline:
            tasks.appendleft((name, task, probe))
            break
        reader.skill = name
        row, _ = trial(reader, probe, calls=4, rank=False)
        responses += 1
        try:
            following = task.send(row["correct"])
        except StopIteration:
            continue
        tasks.append((name, task, following))

    for result in results.values():
        result["families"] = result["names"][1]
    timing = dict(
        limit_seconds=limit,
        elapsed_seconds=round(monotonic() - start, 3),
        responses=responses,
        unfinished=[name for name, _, _ in tasks],
    )
    print("development review", timing, flush=True)
    return dict(**ticket, results=results, retention=retention), timing


def apply_bounded(state, summary, snapshot):
    """Use the original controller for all passes, retention vetoes and provisional results."""
    results = summary["results"]
    check(set(results) == {SKILLS[i] for i in selected(state["update"])}, "Wrong skill rotation")
    failed = set()
    for name, r in results.items():
        check(
            set(r)
            in (
                {"difficulty", "families", "names", "wording"},
                {"difficulty", "families", "names", "wording", "baseline"},
            ),
            "Wrong review fields",
        )
        for key in REQUIRED:
            score = checked(r[key])
            check(score["families"] <= FAMILIES, "Too many families")
            check(score["families"] - score["complete"] <= FAMILIES - REQUIRED[key] + 1, "Late stop")
            if impossible(key, r[key]):
                failed.add(name)
        check(r["families"] == r["names"][1], "Inconsistent review size")
        if r["wording"][1]:
            check(r["names"][1] == FAMILIES and not impossible("names", r["names"]), "Premature wording")
        qualifying = r["wording"][1] == FAMILIES and name not in failed
        expected = qualifying and bool(needs_baseline(state, SKILLS.index(name)))
        check(("baseline" in r) == expected, "Unexpected or missing baseline")
    # The controller stores a null drop for both "no prior baselines" and
    # "incomplete retest". Only the latter makes the whole review provisional.
    prior = state["skills"]
    retention_required = any(s["baselines"] for s in prior)
    apply_review(state, summary, snapshot)
    for i in selected(state["update"]):
        skill = state["skills"][i]
        event = skill["history"][-1]
        baseline = results[SKILLS[i]].get("baseline")
        if baseline is not None and baseline[1] < RETENTION_N:
            # A simultaneous retention veto must not turn an unfinished baseline into a miss.
            skill.update(passes=prior[i]["passes"], misses=prior[i]["misses"], reason="provisional")
            event.update(eligible=False, misses=skill["misses"], passes=skill["passes"], reason=skill["reason"])
            continue
        if SKILLS[i] not in failed or event["eligible"]:
            continue
        if retention_required and event["retention_drop_pp"] is None:
            continue
        # A conclusive miss is the only decision supported by a partial sample.
        # Preserve actual denominators, never invent results for unasked questions.
        skill["misses"] += 1
        skill["passes"] = 0
        skill["reason"] = "prerequisite_practice" if skill["misses"] >= 2 else "below_threshold"
        event.update(early_failure=True, misses=skill["misses"], passes=0, reason=skill["reason"])
