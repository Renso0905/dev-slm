"""Follow-up challenge on visible subject names. Score support only. Keep every miss."""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from string import ascii_lowercase
from time import perf_counter

from benchmark5o.access import ScopedLibrary
from benchmark5o.language import reference
from benchmark_v2.access import tokenizer
from benchmark_v2.record import digest, history
from challenge5n.probes import require
from dev_slm.memory.library import Record, Scope

from .capture import spec
from .linked import LinkedLibrary
from .panel import assignment, prompt, show
from .pressure import NEW, TOPICS, fresh, row
from .search import WorkingLibrary


def blind(theme, seed):
    # Every chain is requested once. No numbering, shorter label, special placement or reserved identifier.
    title, sections, *verbs = TOPICS[theme]
    headings = sections.split()
    rng = random.Random(84107 + seed + theme * 10)
    names = rng.sample(["".join(k).capitalize() for k in product(ascii_lowercase, "aeiou", ascii_lowercase)], 48)
    cards = []
    requests = []
    for j in range(12):
        needed = set()
        for z, verb in enumerate(verbs):
            text = f"{title} {headings[z]}. July {names[4 * j + z]} {verb} {names[4 * j + z + 1]}."
            card = Record("public", str(rng.getrandbits(64)), "semantic", text, "sheet")
            cards.append(card)
            needed.add(card.uid)
        q = f"{title}. Where should {names[4 * j]} go?"
        request = f"Use July records.\nSections: {', '.join(sorted(headings))}.\n{q}\nReply:"
        requests.append((q, request, needed))
    rng.shuffle(cards)
    for q, request, needed in requests:
        yield q, request, cards, needed


def probe(tok, case, cls):
    q, request, cards, needed = case
    require(sum(len(tok.encode(x.text)) for x in cards if x.uid in needed) <= 96, "Infeasible case")
    scope = Scope("open")
    start = perf_counter()
    with ScopedLibrary(tok) if cls == ScopedLibrary else cls(tok, request) as mgr:
        mgr.publish(scope, cards)
        r = mgr.read(scope, q)
        mgr.pack(r)
        result = row(r, needed, perf_counter() - start, public=False)
        mgr.publish(replace(scope, session="foreign"), [replace(x, key=x.key + "f") for x in cards[:3]])
        again = mgr.read(scope, q)
        require(again.searches == r.searches and again.hits == r.hits, "Foreign records changed lookup")
    return result


def compare(tok):
    spec()
    public = []
    previous = None
    for t, lights in assignment():
        visible = []
        for lib in (WorkingLibrary, LinkedLibrary):
            with lib(tok, prompt(t)) as mgr:
                d, _ = show(t, lights, tok, mgr, history(t, previous))
                visible.append(d)
        public.append(dict(key=t.key, same=visible[0] == visible[1], support=visible[1].supported))
        previous = dict(key=t.key, raw=reference(visible[0].view))
    rows = []
    for name in (*NEW, "rotated"):
        for theme in range(3):
            examples = (
                [fresh(theme, i, name) for i in range(8)]
                if name != "rotated"
                else [case for seed in range(4) for case in blind(theme, seed)]
            )
            for i, case in enumerate(examples):
                old, base, linked = [probe(tok, case, c) for c in (ScopedLibrary, WorkingLibrary, LinkedLibrary)]
                rev = probe(tok, (*case[:2], case[2][::-1], case[3]), LinkedLibrary)
                require(linked["trace"] == rev["trace"] and linked["pack"] == rev["pack"], "Changed order")
                rows.append(dict(condition=name, key=f"{theme}/{i}", old=old, base=base, linked=linked))
        print(name, len(rows), flush=True)
    return dict(public=public, rows=rows, design=digest([r["key"] for r in public]))


def summarize(data):
    public = data["public"]
    require(
        [r["key"] for r in public] == [t.key for t, _ in assignment()] and len(data["rows"]) == 240,
        "Follow-up denominator",
    )
    result = {}
    for name in (*NEW, "rotated"):
        group = [x for x in data["rows"] if x["condition"] == name]
        n = 48 if name == "rotated" else 8
        require([r["key"] for r in group] == [f"{a}/{j}" for a in range(3) for j in range(n)], "Incomplete group")
        result[name] = {}
        for policy in ("old", "base", "linked"):
            require(
                all(1 <= r[policy]["calls"] <= 4 and 0 <= r[policy]["tokens"] <= 96 for r in group), "Outside budget"
            )
            result[name][policy] = dict(Counter(r[policy]["reason"] for r in group))
    return dict(
        conditions=result,
        unchanged=sum(r["same"] for r in public),
        unsupported=sum(r["support"] is False for r in public),
        foreign_comparisons=4 * len(data["rows"]),
        reverse_comparisons=len(data["rows"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = compare(tokenizer(args.tokenizer))
    print(summarize(data))
    with args.out.open("x") as out:
        json.dump(data, out, sort_keys=True)
