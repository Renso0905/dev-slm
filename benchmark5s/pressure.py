"""Paired public retrieval challenge. Measure availability separately from reader accuracy."""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmark5o.access import ScopedLibrary
from benchmark5o.forms import SIX, period, worlds
from benchmark_v2.access import tokenizer
from benchmark_v2.forms import Card
from benchmark_v2.record import digest
from challenge5n.probes import require
from dev_slm.memory.library import Record, Scope
from protocol5p.pressure import make_case
from protocol5p.query import CASES, CROWDED

from .capture import PIN, spec
from .panel import prompt, show
from .search import WorkingLibrary

ORIGINAL = (*CASES, "neutral_256", "neutral_2048")
NEW = ("bulletins", "varied", "competing", "saturated")
TOPICS = (
    ("Parcel", "intake transit pickup", "left a parcel marked", "travels by", "unloads at"),
    ("Theatre", "casting rehearsal costume", "was assigned to", "practices in", "keeps costumes in"),
    ("Clinic", "referral roster office", "was referred to", "belongs to", "meets in"),
)
NAMES = (
    "Ada Leon Rhea Jules Dale Alma Ross Juno Opal Skye Nile Moon "
    "Dawn Glen Park Hill Maple Reed Wren Pine Elm Wave Aster Birch"
).split()
NOTICES = (
    "Fire drill on Friday",
    "Large meeting postponed",
    "Broken window reported",
    "Deliver badges to reception",
    "Read safety guide",
    "Coffee machine repaired",
    "Return spare equipment",
    "Leave umbrellas downstairs",
    "Front steps painted",
    "Water supply restored",
    "Roof work scheduled",
    "Volunteer cover needed",
)


def fresh(theme, i, condition):
    """New public filing examples only. No answer choices or scorer records enter search."""
    title, fields, *verbs = TOPICS[theme]
    fields = fields.split()
    rng = random.Random(1000 * theme + i)
    names = NAMES.copy()
    rng.shuffle(names)
    title += chr(65 + i)
    q = f"{title}. Where should {names[0]} go?"
    request = f"Use July records.\nSections: {', '.join(sorted(fields))}.\n{q}\nReply:"
    cards = []
    needed = set()

    def line(j, body, main=False):
        key = str(rng.getrandbits(64))
        cards.append(Record("public", key, "semantic", f"{title} {fields[j]}. July {body}.", "sheet"))
        if main:
            needed.add(cards[-1].uid)

    for j, v in enumerate(verbs):
        line(j, f"{names[j]} {v} {names[j + 1]}", True)
    if condition in ("bulletins", "varied"):
        for k, text in enumerate(NOTICES):
            line(k % 3, text if condition == "varied" else f"General meeting notice {k}")
    else:
        # Other chains are valid for different people. Their headers, date and prose are identical in form.
        for k in range(1, 5 if condition == "competing" else 12):
            for j, v in enumerate(verbs):
                line(j, f"{names[(4 * k + j) % 24]}{k} {v} {names[(4 * k + j + 1) % 24]}{k}")
    rng.shuffle(cards)
    return q, request, cards, needed


def reason(needed, visible, candidates):
    missing = needed - visible
    absent = missing - candidates
    if not missing:
        return "complete"
    if absent == missing:
        return "never_candidates"
    return "mixed" if absent else "packing_only"


def row(read, required, elapsed, *, public):
    def uid(x):
        return x.split(".", 1)[1] if public else x

    seen = {uid(h.record.uid) for h in read.hits}
    candidates = {uid(k) for call in read.searches for k in call["candidates"]}
    require(len(read.searches) <= 4 and read.tokens <= 96 and seen <= candidates, "Search trace")
    replaced = any(set(a["selected"]) - set(b["selected"]) for a, b in zip(read.searches, read.searches[1:]))
    return dict(
        reason=reason(required, seen, candidates),
        missing=len(required - seen),
        absent=len(required - candidates),
        calls=len(read.searches),
        tokens=read.tokens,
        evicted=replaced,
        elapsed_ms=elapsed * 1000,
        pack=digest([h.ids for h in read.hits]),
        trace=digest(read.searches),
    )


def paired_public(t, tok):
    results = {}
    for policy, cls in (("old", ScopedLibrary), ("new", WorkingLibrary)):
        start = perf_counter()
        with cls(tok) if policy == "old" else cls(tok, prompt(t)) as mgr:
            d, r = show(t, (), tok, mgr)
            result = row(r, t.required, perf_counter() - start, public=True)
            require((result["reason"] == "complete") == d.supported, "Wrong support")
            if policy == "old":
                original = d.view.prompt
            else:
                require(d.view.prompt == original, "Changed prompt")
                require(all(len(c["candidates"]) <= 8 and c["tokens"] <= 96 for c in r.searches), "Candidate overflow")
            results[policy] = result
    return results


def paired_fresh(tok, theme, i, name):
    q, request, cards, needed = fresh(theme, i, name)
    require(sum(len(tok.encode(x.text)) for x in cards if x.uid in needed) <= 96, "Fresh proof too long")
    scope = Scope("open")
    results = {}
    for policy, manager in (
        ("old", ScopedLibrary(tok)),
        ("new", WorkingLibrary(tok, request)),
        ("reversed", WorkingLibrary(tok, request)),
    ):
        start = perf_counter()
        with manager:
            manager.publish(scope, cards[::-1] if policy == "reversed" else cards)
            r = manager.read(scope, q)
            manager.pack(r)
            result = row(r, needed, perf_counter() - start, public=False)
            if policy == "reversed":
                require(all(result[k] == results["new"][k] for k in ("reason", "trace", "pack")), "Order dependence")
            else:
                results[policy] = result
    return results


def exercise(tok):
    spec()
    rows = []
    for name in ORIGINAL:
        for w in worlds():
            for v in ("search",) if name.startswith("neutral") else SIX:
                t = make_case(w, v, "original" if name in CROWDED else name)
                if name in CROWDED:
                    stamp = period(w) + " " if name == "same_month" else ""
                    extra = tuple(
                        Card(f"memo{i}", f"{w.title} {w.fields[i % w.depth]}. {stamp}Staff notice number {i}.")
                        for i in range(12)
                    )
                    t = replace(t, cards=extra + t.cards)
                rows.append(dict(name=name, key=t.key, **paired_public(t, tok)))
        print(name, len(rows), flush=True)
    for name in NEW:
        for theme in range(3):
            for i in range(8):
                rows.append(dict(name=name, key=f"{theme}/{i}", **paired_fresh(tok, theme, i, name)))
        print(name, len(rows), flush=True)
    return dict(config=PIN, rows=rows)


def summarize(data):
    require(data["config"] == PIN and len(data["rows"]) == 608, "Bad experiment")
    result = {}
    for name in (*ORIGINAL, *NEW):
        group = [r for r in data["rows"] if r["name"] == name]
        keys = (
            [f"{a}/{i}" for a in range(3) for i in range(8)]
            if name in NEW
            else [
                f"{w.number:02}/fixed_library/{v}"
                for w in worlds()
                for v in (("search",) if name.startswith("neutral") else SIX)
            ]
        )
        require([r["key"] for r in group] == keys, "Changed denominator")
        result[name] = {}
        for policy in ("old", "new"):
            trials = [r[policy] for r in group]
            require(
                all(
                    1 <= r["calls"] <= 4
                    and 0 <= r["tokens"] <= 96
                    and r["elapsed_ms"] >= 0
                    and r["reason"] in ("complete", "packing_only", "never_candidates", "mixed")
                    and (r["missing"] == 0) == (r["reason"] == "complete")
                    for r in trials
                ),
                "Bad measurement",
            )
            reasons = Counter(r["reason"] for r in trials)
            stats = dict(
                turns=len(group),
                supported=reasons["complete"],
                failures={k: v for k, v in reasons.items() if k != "complete"},
                evictions=sum(r["evicted"] for r in trials),
                missing=sum(r["missing"] for r in trials),
                absent=sum(r["absent"] for r in trials),
                max_tokens=max(r["tokens"] for r in trials),
                max_calls=max(r["calls"] for r in trials),
                median_ms=round(median(r["elapsed_ms"] for r in trials), 3),
            )
            if name in CASES:
                stats["sixes"] = sum(all(r["reason"] == "complete" for r in trials[j : j + 6]) for j in range(0, 96, 6))
                stats["goal_pool_changes"] = sum(trials[j]["pack"] != trials[j + 2]["pack"] for j in range(0, 96, 6))
            result[name][policy] = stats
        result[name]["lost"] = sum(r["old"]["reason"] == "complete" and r["new"]["reason"] != "complete" for r in group)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = exercise(tokenizer(args.tokenizer))
    print(summarize(data))
    with args.out.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
