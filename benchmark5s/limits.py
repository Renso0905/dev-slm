"""Post-lock stress test for ambiguous calendar prose versus enforceable validity intervals."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from benchmark_v2.access import tokenizer
from benchmark_v2.record import digest
from challenge5n.probes import require
from dev_slm.memory.library import Scope

from .crowd import blind
from .final import contract
from .linked import LinkedLibrary
from .pressure import reason

MONTHS = "January February March April May June July August September October November December".split()


def calendar_view(scope, request, records):
    """Single-year index only. Require a printed filing month and never replace existing validity rules."""
    first = request.split("\n", 1)[0].split()
    require(len(first) == 3 and first[0] == "Use" and first[2] == "records.", "Missing filing period")
    selected = MONTHS.index(first[1]) + 1
    require(scope.time in (0, selected), "Conflicting query date")
    result = []
    for card in records:
        require(card.start == 0 and card.until is None, "Existing validity restriction")
        body = card.text.partition(". ")[2].split()
        require(bool(body) and body[0] in MONTHS, "Missing document month")
        number = MONTHS.index(body[0]) + 1
        result.append(replace(card, start=number, until=number + 1))
    return replace(scope, time=selected), result


def run(tok):
    contract()
    rows = []
    for theme in range(3):
        for seed in range(4):
            cases = list(blind(theme, seed))
            first = cases[0][0].split()[-2]
            catalog = []
            for month, (q, request, cards, needed) in enumerate(cases, 1):
                source = q.split()[-2]
                for card in cards:
                    if card.uid in needed:
                        text = card.text.replace("July ", MONTHS[month - 1] + " ").replace(
                            " " + source + " ", " " + first + " "
                        )
                        catalog.append(replace(card, text=text))
            require(len(catalog) == 36, "Calendar design")
            for month, (_, _, _, needed) in enumerate(cases, 1):
                q = cases[0][0]
                request = cases[0][1].replace("July ", MONTHS[month - 1] + " ")
                require(sum(len(tok.encode(x.text)) for x in catalog if x.uid in needed) <= 96, "Infeasible proof")
                record = dict(theme=theme, seed=seed, month=month)
                for kind in ("prose", "intervals"):
                    scope = Scope("date-check")
                    sources = catalog
                    if kind == "intervals":
                        scope, sources = calendar_view(scope, request, catalog)
                    with LinkedLibrary(tok, request) as mgr:
                        mgr.publish(scope, sources)
                        r = mgr.read(scope, q)
                        mgr.pack(r)
                        candidates = {k for s in r.searches for k in s["candidates"]}
                        require(r.tokens <= 96 and len(r.searches) <= 4, "Invalid budget")
                        record[kind] = reason(needed, r.visible, candidates)
                        record[kind + "_trace"] = digest(r.searches)
                rows.append(record)
    return rows


def summary(rows):
    require(
        [(x["theme"], x["seed"], x["month"]) for x in rows]
        == [(t, s, m) for t in range(3) for s in range(4) for m in range(1, 13)],
        "Calendar denominator",
    )
    return {k: dict(Counter(r[k] for r in rows)) for k in ("prose", "intervals")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = run(tokenizer(args.tokenizer))
    print(summary(rows))
    with args.out.open("x") as f:
        json.dump(rows, f, sort_keys=True)
