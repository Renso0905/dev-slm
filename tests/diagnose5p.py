"""Attribute public misses to the actual candidate lists or to later packing. No predictions produced."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from benchmark5o.access import ScopedLibrary, deliver
from benchmark5o.forms import SIX, period, worlds
from benchmark_v2.access import tokenizer
from benchmark_v2.forms import Card
from benchmark_v2.record import sha
from challenge5n.probes import require
from protocol5p.pressure import make_case
from protocol5p.query import CASES, CROWDED, SectionQuery


def classify(required, visible, candidates):
    missing = required - set(visible)
    if not missing:
        return "complete"
    if not missing.intersection(candidates):
        return "never_candidates"
    return "packing_only" if missing <= candidates else "mixed"


def diagnose(root, tok):
    comparison = json.loads((root / "comparison.json").read_bytes())
    expected = {(r["condition"], r["policy"], r["key"]): r for r in comparison["rows"]}
    require(len(expected) == 1440, "Incomplete comparison")
    results = {}
    for case in CASES:
        counts = Counter()
        for w in worlds():
            for v in SIX:
                t = make_case(w, v, "original" if case in CROWDED else case)
                if case in CROWDED:
                    date = period(w) + " " if case == "same_month" else ""
                    memos = tuple(
                        Card(f"memo{i}", f"{w.title} {w.fields[i % w.depth]}. {date}Staff notice number {i}.")
                        for i in range(12)
                    )
                    t = replace(t, cards=memos + t.cards)
                required = sum(len(tok.encode(c.text)) for c in t.cards if c.uid in t.required)
                require(required <= 96, "Required evidence alone over budget")
                prompt = None
                for policy in ("fixed", "dated"):
                    manager = ScopedLibrary(tok) if prompt is None else SectionQuery(tok, prompt, dated=True)
                    with manager:
                        d, r = deliver(t, tok, manager)
                        prior = expected[case, policy, t.key]
                        require(
                            (d.packed_sha256, d.supported) == (prior["pack"], prior["visible"]), "Different evidence"
                        )
                        prompt = d.view.prompt
                        restrict = {s.partition(".")[2] for step in r.searches for s in step["candidates"]}
                        outcome = classify(t.required, d.visible, restrict)
                        require((outcome == "complete") == d.supported, "Support mismatch")
                        counts[policy + "_" + outcome] += 1
                        if outcome != "complete":
                            counts[policy + "_missing_links"] += len(t.required - set(d.visible))
                            counts[policy + "_links_never_candidates"] += len(t.required - restrict)
        results[case] = dict(counts)
    return dict(by_case=results, source=sha(Path(__file__)), comparison=sha(root / "comparison.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    data = diagnose(args.root, tokenizer(args.tokenizer))
    with (args.root / "diagnosis.json").open("x") as stream:
        json.dump(data, stream, sort_keys=True)
    print(data)
