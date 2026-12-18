"""Measure exposure, never infer a novel structure just from a lexical miss."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmark_v2.access import tokenizer
from challenge5n.exposure import INDEX, WORKSHOP, Screen, frame_pairs, read, windows
from challenge5n.probes import require
from challenge5n.structure import compare

from .access import inspect
from .factorial import ScopedLibrary, display, extra
from .forms import panel

PAIR = re.compile(r"\b(?:both|pair|two|left|right)\b.{0,48}\b(?:same|match|equal|alike|different|differ|unequal)\b")
SWAP = re.compile(
    r"\b(?:reverse|invert|opposite|instead|exchange|swap|"
    r"other (?:of (?:the )?two (?:possible )?)?(?:results?|answers?|choices?))\b"
)


def structural(text):
    s = " ".join(text.lower().split())
    counts = compare(s) if "same role as" in s else Counter()
    if re.search(r"\b(?:xnor|xor|exclusive or)\b", s) and re.search(r"\b(?:inputs?|bits?|values?)\b", s):
        counts["binary_logic_texts"] += 1
        if "xnor" in s and "both inputs are the same" in s:
            counts["explicit_equality_gate"] += 1
    for m in PAIR.finditer(s):
        context = s[max(0, m.start() - 90) : m.end() + 140]
        if SWAP.search(context):
            counts["conditional_pair_candidates"] += 1
            if re.search(r"\b(?:lamp|lamps|lights?|signals?)\b", context):
                counts["signal_reversal_candidates"] += 1
    if " chose " in s or " refused " in s or " missed " in s:
        # Match the new signed predicates in either polarity, masking the endpoints.
        edges = re.findall(r"\b([a-z]+) (?:chose|refused|missed) ([a-z]+)\b", s)
        following = set(re.findall(r"\b([a-z]+) (?:continues to|ends at|quotes|predicts) [a-z]+\b", s))
        if any(y in following for x, y in edges):
            counts["signed_chain_candidates"] += 1
    return counts


def public(tok):
    turns = panel()
    units = {t.question for t in turns} | {c.text for t in turns for c in t.cards}
    spans = set()
    paths = set()
    for t in turns:
        v = inspect(t, tok).view
        if v.lamps:
            units.add(next(x for x in v.prompt.splitlines() if x.startswith("Left light ")))
        spans.update(windows(tuple(tok.encode(v.prompt)), 32))
        spans.update(windows(tuple(i for s in v.records for i in tok.encode(s)), 32))
        paths.update(frame_pairs(" ".join((*v.local, *v.records)).lower()))
    for t, lamps in extra():
        with ScopedLibrary(tok) as manager:
            d, _ = display(t, lamps, tok, manager)
        spans.update(windows(tuple(tok.encode(d.view.prompt)), 32))
    signals = [x for x in units if x.startswith("Left light ")]
    require(
        len(signals) == 4 and all(structural(x)["signal_reversal_candidates"] for x in signals),
        "Structural screen misses the actual rule",
    )
    return units, spans, paths


def scan(tok, j, workshop, out):
    screen = Screen(tok, *public(tok))
    structure = defaultdict(Counter)
    candidates = defaultdict(list)

    def add(bucket, text, ids=None):
        screen.add(bucket, text, tok.encode(text) if ids is None else ids)
        counts = structural(text)
        structure[bucket].update(counts)
        if counts["conditional_pair_candidates"] or counts["signed_chain_candidates"]:
            candidates[bucket].append(screen.counts[bucket]["units"] - 1)

    for root, pin in ((j, INDEX), (workshop, WORKSHOP)):
        files = json.loads(read(root / "manifest.json", pin))["files"]

        def load(name):
            return read(root / name, files[name])

        def rows(name):
            return map(json.loads, load(name).splitlines())

        if pin == INDEX:
            for k in ["index", *(f"worlds/{i}" for i in range(6))]:
                a, b = ("index/documents.jsonl", "index/content.bin") if k == "index" else (k + ".jsonl", k + ".bin")
                tokens = np.frombuffer(load(b), dtype="<u2")
                pos = 0
                for r in rows(a):
                    require(r["offset"] == pos and r["split"] in ("train", "validation"), "Unexpected candidate")
                    end = pos + r["n"]
                    add("5j_" + k.split("/")[0] + "_" + r["split"], r["text"], tokens[pos:end])
                    pos = end
                require(pos == len(tokens), "Incomplete token census")
                print(k, pos, flush=True)
            for r in json.loads(load("replay/forward.json")):
                require(r["split"] in ("train", "validation"), "Wrong replay split")
                add("5j_forward_" + r["split"], r["text"], r["ids"])
            names = [f"books/{i}.jsonl" for i in range(6)]
        else:
            for k in ("train", "validation"):
                for r in rows(k + ".jsonl"):
                    add("5l_" + k, r["text"])
            names = ["books.jsonl"]
        for name in names:
            for r in rows(name):
                if pin == INDEX:
                    require(r["split"] in ("train", "validation"), "Wrong book split")
                for rec in r["records"]:
                    add("5j_books_" + r["split"] if pin == INDEX else "5l_books", rec["text"])
    for name, content in (
        ("matches", screen.flagged),
        ("possible", candidates),
        ("screen", dict(**screen.result(), structures=dict(structure))),
    ):
        with (out / (name + ".json")).open("x") as f:
            json.dump(content, f, sort_keys=True)
    print("Completed", screen.result()["flags"], dict(structure))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("tokenizer", "j", "workshop", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    scan(tokenizer(a.tokenizer), a.j, a.workshop, a.output)
