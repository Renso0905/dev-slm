"""Materialize the entire 5Q no-feedback trajectory. Workers own no learner or optimizer."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from curriculum5q.report import REPORT, read
from dev_slm.data.development_sources import sha
from dev_slm.train.development import REVIEWS, SOURCES, apply_review, digest, initial, ticket
from dev_slm.train.scenarios import advance_plan

PARENT = "c2bd7964e6063d6c7f04e5feaf21bd4c5064d0103524ac710de46439157f5937"
NAMES = (*SOURCES, "workshop")
FIELDS = (
    "physical",
    "padding",
    "compute_positions",
    "enabled",
    "hits",
    "attempts",
    "calls",
    "positives",
    "dependent",
    "supported",
    "workshop_segments",
    "events_book",
    "events_mixed",
    "events_missing",
    "events_local",
    "events_irrelevant",
)


def reference():
    check(sha(REPORT) == PARENT, "Changed 5Q evidence")
    return read(REPORT)


def charges(batches, ledger):
    counts = Counter(dict.fromkeys(NAMES, 0))
    targets = counts.copy()
    heads = [0] * 4
    other = Counter()
    for batch in batches:
        m = batch.stats
        check(m["valid"] + m["padding"] == m["physical"] and m["valid"] > 0 and m["padding"] >= 0, "Padding")
        check(
            not m["duplicates"] and not m["fixture"] and m.get("dependent", 0) == m.get("supported", 0), "Unsafe batch"
        )
        check(
            set(m["by_source"]) == set(m["sources"]) and sum(m["by_source"].values()) == m["scored"][0], "Attribution"
        )
        counts.update(m["sources"])
        targets.update(m["by_source"])
        for i, x in enumerate(m["scored"]):
            heads[i] += x
        other.update({k: m.get(k, 0) for k in FIELDS})
        other["contrast_batches"] += int(m["positives"] > 0)
        other["segment_calls"] += len(batch.segments)
        other["memory_rows"] += len(batch.origins)
    check(counts == Counter(ledger["delivered"]) and set(counts) == set(NAMES), "Delivery mismatch")
    return dict(windows=dict(counts), targets=dict(targets), heads=heads, stats=dict(other))


def prepare(corpus, state, cursor, width):
    start = perf_counter()
    new, after, plan, batches, ledger = corpus.prepare(state, cursor, width)
    delta = charges(batches, ledger)
    check(sum(delta["windows"].values()) == 32 and delta["stats"]["physical"] == 32768, "Incomplete update")
    record = dict(update=new["update"], plan=digest(plan), ledger=digest(ledger), width=width, **delta)
    return new, after, plan, batches, record, perf_counter() - start


def part(index, workshop, tokenizer, start, end):
    torch.set_num_threads(1)
    corpus = Curriculum(index, workshop, tokenizer)
    check(corpus.allocation.fingerprint == reference()["manifest"]["allocation"], "Wrong implementation")
    state = initial()
    cursor = Cursor()
    for _ in range(start):
        cursor, _ = corpus.allocation.route(advance_plan(state, "none"), cursor)
    rows = []
    times = []
    for u in range(start + 1, end + 1):
        state, cursor, plan, batches, record, elapsed = prepare(corpus, state, cursor, 8)
        if u in REVIEWS:
            apply_review(state, dict(**ticket(state, "fixture"), results={}, retention={}), "fixture")
        rows.append(record)
        times.append(elapsed)
        del batches
        if (u - start) % 100 == 1:
            print(start, u, flush=True)
    return rows, times


def collect(index, workshop, tokenizer, out, workers):
    check(1 <= workers <= 8, "Worker count")
    ref = reference()["loader"]
    rows = []
    times = []
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(part, index, workshop, tokenizer, 3052 * i // workers, 3052 * (i + 1) // workers)
            for i in range(workers)
        ]
        for task in jobs:
            events, timing = task.result()
            rows.extend(events)
            times.extend(timing)
    check([r["update"] for r in rows] == list(range(1, 3053)), "Missing updates")
    for i in range(4):
        check(sum(r["heads"][i] for r in rows) == ref["counts"][f"head{i + 1}"], "Head drift")
    for k in NAMES:
        check(
            sum(r["windows"][k] for r in rows) == ref["sources"][k]
            and sum(r["targets"][k] for r in rows) == ref["counts"]["targets_8_" + k],
            "Source drift",
        )
    for k in set(FIELDS) & ref["counts"].keys():
        check(sum(r["stats"][k] for r in rows) == ref["counts"][k], k)
    with out.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                parent=PARENT,
                workers=workers,
                wall_seconds=perf_counter() - start,
                seconds=times,
                rows=rows,
                trace=digest(rows),
                optimizer_steps=0,
            ),
            f,
            sort_keys=True,
        )
    print(len(rows), digest(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "workshop", "tokenizer", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=5)
    collect(**vars(p.parse_args()))
