"""Recheck the final public panel against the pinned 5J and 5L input inventories only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmark5o.exposure import structural
from benchmark5o.language import reference
from benchmark_v2.access import tokenizer
from benchmark_v2.record import history
from challenge5n.exposure import INDEX, WORKSHOP, Screen, frame_pairs, read, windows
from challenge5n.probes import require

from .final import contract
from .linked import LinkedLibrary
from .panel import assignment, prompt, show


def visible(tok):
    units = set()
    spans = set()
    paths = set()
    previous = None
    for t, lamps in assignment():
        with LinkedLibrary(tok, prompt(t)) as lib:
            d, _ = show(t, lamps, tok, lib, history(t, previous))
        units.add(t.question)
        units.update(c.text for c in t.cards)
        units.update(d.view.local)
        units.update(s for s in d.view.prompt.splitlines() if s.startswith("Left light "))
        spans.update(windows(tuple(tok.encode(d.view.prompt)), 32))
        spans.update(windows(tuple(i for s in d.view.records for i in tok.encode(s)), 32))
        paths.update(frame_pairs(" ".join((*d.view.local, *d.view.records)).lower()))
        previous = dict(key=t.key, raw=reference(d.view))
    return units, spans, paths


def inventory(root, pin):
    files = json.loads(read(root / "manifest.json", pin))["files"]

    def load(name):
        return read(root / name, files[name])

    def rows(name):
        return map(json.loads, load(name).splitlines())

    if pin == INDEX:
        for name in ("index", *(f"worlds/{k}" for k in range(6))):
            texts, binary = (
                ("index/documents.jsonl", "index/content.bin") if name == "index" else (name + ".jsonl", name + ".bin")
            )
            ids = np.frombuffer(load(binary), dtype="<u2")
            offset = 0
            for r in rows(texts):
                require(offset == r["offset"] and r["split"] in ("train", "validation"), "Index drift")
                end = offset + r["n"]
                yield f"5j_{name.split('/')[0]}_{r['split']}", r["text"], ids[offset:end]
                offset = end
            require(offset == len(ids), "Token mismatch")
            print(name, offset, flush=True)
        for r in json.loads(load("replay/forward.json")):
            yield "5j_forward_" + r["split"], r["text"], r["ids"]
        books = [f"books/{k}.jsonl" for k in range(6)]
    else:
        for split in ("train", "validation"):
            for r in rows(split + ".jsonl"):
                yield "5l_" + split, r["text"], None
        books = ["books.jsonl"]
    for name in books:
        for r in rows(name):
            for record in r["records"]:
                yield ("5j_books_" + r["split"] if pin == INDEX else "5l_books"), record["text"], None


def scan(tok, index, workshop):
    contract()
    screen = Screen(tok, *visible(tok))
    structure = defaultdict(Counter)
    possible = Counter()
    for root, pin in ((index, INDEX), (workshop, WORKSHOP)):
        for bucket, text, ids in inventory(root, pin):
            screen.add(bucket, text, ids if ids is not None else tok.encode(text))
            counts = structural(text)
            structure[bucket].update(counts)
            possible[bucket] += int(bool(counts["conditional_pair_candidates"] or counts["signed_chain_candidates"]))
    return dict(
        **screen.result(), structure=structure, possible=possible, alerts=screen.flagged, novelty_clearance=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tok", "index", "workshop", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    result = scan(tokenizer(args.tok), args.index, args.workshop)
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(result["flags"], sum(result["possible"].values()))
