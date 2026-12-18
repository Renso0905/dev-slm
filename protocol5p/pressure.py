"""Measure retrieval on public 5O queries with synthetic foreground and foreign records."""

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from benchmark5o.access import ScopedLibrary, deliver
from benchmark5o.forms import SIX, trial, worlds
from benchmark5o.language import reference
from benchmark_v2.access import tokenizer
from benchmark_v2.forms import Card
from benchmark_v2.record import digest, sha
from challenge5n.probes import require
from dev_slm.memory.library import Record

# All additions are public test fixtures. No private publication, candidate corpus or learner involved.
CONDITIONS = ("original", "neutral_256", "neutral_2048", "topic_first", "topic_last")


def make_case(w, v, condition):
    require(condition in CONDITIONS, "Unknown public pressure condition")
    t = trial(w, "fixed_library", v)
    if condition == "original":
        return t
    if condition.startswith("neutral"):
        cards = tuple(
            Card(f"catalog{i}", f"Meadow archive. Garden notes volume {i}.")
            for i in range(int(condition.split("_")[1]))
        )
    else:
        cards = tuple(Card(f"catalog{i}", f"{w.title} archive. Staff notice number {i}.") for i in range(12))
    return replace(t, cards=cards + t.cards if condition == "topic_first" else t.cards + cards)


def measure(t, tok):
    with ScopedLibrary(tok) as mgr:
        start = time.perf_counter()
        d, selection = deliver(t, tok, mgr)
        ready = time.perf_counter()
        scope = selection.scope

        def signature(r):
            batch = mgr.pack(r)
            packed = []
            if batch is not None:
                valid = batch.chunk_tok_valid[0, 0]
                packed = batch.unique_ep_ids.flatten()[batch.chunk_tok_flat_idx[0, 0][valid]].tolist()
            return digest([r.searches, [(h.record.uid, h.origins) for h in r.hits], packed])

        def timed_read():
            begin = time.perf_counter()
            read = mgr.read(scope, t.question, budget=96, calls=4)
            stop = time.perf_counter()
            return signature(read), stop - begin

        original, latency = timed_read()
        # Display-order changes follow retrieval. Compare unmodified rankings and their packed inputs.
        if t.variant != "irrelevant":
            require(original == signature(selection), "Non-repeatable permitted ranking")
        for label in (t.world.title, "Unlisted"):
            mgr.publish(
                replace(scope, session="other" + label),
                [
                    Record("paper", f"held{i}", "semantic", f"{label} staff notice number {i}.", "filler")
                    for i in range(20)
                ],
            )
            require(timed_read()[0] == original, "Foreign material changed search")
        require(d.calls <= 4 and d.tokens <= 96, "Outside search budget")
        return dict(
            key=t.key,
            catalog=len(t.cards),
            supported=d.supported,
            correct=reference(d.view) == t.expected,
            ranking=original,
            calls=d.calls,
            source_ids=d.tokens,
            end_to_end_ms=round(1000 * (ready - start), 4),
            read_ms=round(1000 * latency, 4),
        )


def run(tok):
    measurements = {}
    for name in CONDITIONS:
        variants = SIX if name in ("original", "topic_first", "topic_last") else ("search",)
        rows = [measure(make_case(w, v, name), tok) for w in worlds() for v in variants]
        measurements[name] = rows
        print(name, len(rows), sum(r["supported"] for r in rows), flush=True)
    return dict(schema="public-catalog-pressure.1", source=sha(Path(__file__)), measurements=measurements)


def summarize(data):
    require(
        data["schema"] == "public-catalog-pressure.1" and data["source"] == sha(Path(__file__)), "Stress code changed"
    )
    groups = data["measurements"]
    require(set(groups) == set(CONDITIONS), "Missing stress condition")
    summary = {}
    for name, rows in groups.items():
        variants = SIX if name in ("original", "topic_first", "topic_last") else ("search",)
        expected = [make_case(w, v, name) for w in worlds() for v in variants]
        require([t.key for t in expected] == [r["key"] for r in rows], "Invalid stress denominator")
        totals = defaultdict(list)
        for t, r in zip(expected, rows, strict=True):
            require(
                r["catalog"] == len(t.cards) and type(r["supported"]) is bool and type(r["correct"]) is bool,
                "Wrong fixture or result",
            )
            require(
                0 <= r["source_ids"] <= 96 and 1 <= r["calls"] <= 4 and len(r["ranking"]) == 64, "Invalid search trace"
            )
            totals[t.world.number].append(r["supported"] and r["correct"])
        timing = {}
        for field in ("read_ms", "end_to_end_ms"):
            samples = sorted(r[field] for r in rows)
            require(all(math.isfinite(x) and x >= 0 for x in samples), "Invalid timing")
            timing[field] = dict(
                median=round(statistics.median(samples), 3), p95=samples[math.ceil(0.95 * len(samples)) - 1]
            )
        base = [r for r in rows if r["key"].endswith("/search")]
        summary[name] = dict(
            turns=len(rows),
            base_support=sum(r["supported"] for r in base),
            visible_support=sum(r["supported"] for r in rows),
            script_correct=sum(r["correct"] for r in rows),
            complete_supported_sets=sum(all(x) for x in totals.values()) if len(variants) == 6 else None,
            timings=timing,
        )
    return dict(
        by_condition=summary,
        foreign_comparisons=sum(2 * len(r) for r in groups.values()),
        changed_ranking_with_permitted_reorder=sum(
            a["ranking"] != b["ranking"] for a, b in zip(groups["topic_first"], groups["topic_last"], strict=True)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    output = run(tokenizer(args.tokenizer))
    print(summarize(output))
    with args.out.open("x") as f:
        json.dump(output, f, sort_keys=True, allow_nan=False)
