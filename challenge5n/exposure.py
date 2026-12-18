"""Read only pinned local training candidates. All outputs are aggregate counts."""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmark_v2.access import inspect, tokenizer
from benchmark_v2.forms import panel

INDEX = "8755b6fe285c77917a301de6cae01bf32c7064b7542263f1dad43ed69da4eec5"
WORKSHOP = "b2011f11be5ca50a8ca86a006882850e71957b42dee8199b3c649870fa6f09bd"
WORD = re.compile("[a-z0-9]+")
# Match the public relational predicates without any publication or entity names.
FRAME = re.compile(
    r"\b([a-z]+) (boards|ends at|continues to|heard only|quotes|predicts|stands for|"
    r"taught|learned from|matches|opposes|wins at|loses at) ([a-z]+)\b"
)


def check(ok):
    if not ok:
        raise ValueError("Corpus identity, bounds or split mismatch")


def read(path, pin):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin)
    return data


def triples(words):
    return set(zip(words, words[1:], words[2:]))


def windows(seq, n):
    return {seq[i : i + n] for i in range(len(seq) - n + 1)}


def frame_pairs(text):
    edges = FRAME.findall(text)
    return {(a, b) for x, a, y in edges for z, b, t in edges if y == z and x != t}


def public(tok):
    turns = panel()
    units = {t.question for t in turns} | {c.text for t in turns for c in t.cards}
    spans = set()
    paths = set()
    for t in turns:
        v = inspect(t, tok).view
        # Check literal prompts, local text and packed source streams separately.
        spans.update(windows(tuple(tok.encode(v.prompt)), 32))
        spans.update(windows(tuple(i for s in v.records for i in tok.encode(s)), 32))
        paths.update(frame_pairs(" ".join((*v.local, *v.records)).lower()))
    return units, spans, paths


class Screen:
    def __init__(self, tok, units, spans, paths):
        self.paths = paths
        self.labels = {tuple(WORD.findall(s.lower())) for s in units}
        self.ids = {tuple(tok.encode(s)) for s in units}
        self.max_ids = max(map(len, self.ids))
        self.prefix = set()
        self.index = defaultdict(list)
        self.ngrams = set()
        for item in self.labels:
            tri = triples(item)
            for key in tri:
                self.index[key].append((item, tri))
            self.ngrams.update(windows(item, 5))
            self.prefix.update(windows(item, 3))
        self.max_tri = max(len(triples(x)) for x in self.labels)
        self.spans = {np.array(s, dtype="<u2").tobytes() for s in spans}
        self.first = {s[:8] for s in self.spans}
        self.counts = defaultdict(Counter)
        self.flagged = defaultdict(list)

    def add(self, bucket, text, ids):
        c = self.counts[bucket]
        c["units"] += 1
        c["ids"] += len(ids)
        w = tuple(WORD.findall(text.lower()))
        hits = set()
        if w in self.labels:
            hits.add("normalized")
        if len(ids) <= self.max_ids and tuple(ids) in self.ids:
            hits.add("tokens")
        if len(ids) >= 32:
            raw = np.asarray(ids, dtype="<u2").tobytes()
            if any(raw[i : i + 8] in self.first and raw[i : i + 64] in self.spans for i in range(0, len(raw) - 63, 2)):
                hits.add("span32")
        tri = triples(w)
        shared = tri.intersection(self.prefix)
        if shared:
            c["shares_trigram"] += 1
            keys = {item for k in shared for item, _ in self.index[k]}
            if len(tri) * 4 <= self.max_tri * 5 and any(
                5 * len(tri.intersection(t)) >= 4 * len(tri.union(t)) for k in shared for _, t in self.index[k]
            ):
                hits.add("jaccard80")
            if any(w[i : i + 5] in self.ngrams for i in range(len(w) - 4)):
                hits.add("five_word")
            if any(
                (" " + " ".join(min((w, key), key=len)) + " ") in (" " + " ".join(max((key, w), key=len)) + " ")
                for key in keys
                if len(key) != len(w)
            ):
                hits.add("contained_either_direction")
        if frame_pairs(text.lower()).intersection(self.paths):
            hits.add("linked_predicates")
        if hits:
            c.update(hits)
            self.flagged[bucket].append(
                dict(index=c["units"] - 1, types=sorted(hits), sha256=sha256(text.encode()).hexdigest())
            )

    def result(self):
        return dict(
            manifests=[INDEX, WORKSHOP],
            unique_units=len(self.labels),
            token_spans=len(self.spans),
            linked_predicate_patterns=len(self.paths),
            counts=dict(self.counts),
            flags=sum(map(len, self.flagged.values())),
        )


def scan(tok, j, workshop):
    screen = Screen(tok, *public(tok))
    for root, pin in ((j, INDEX), (workshop, WORKSHOP)):
        files = json.loads(read(root / "manifest.json", pin))["files"]

        def load(name):
            return read(root / name, files[name])

        def rows(name):
            return map(json.loads, load(name).splitlines())

        if pin == INDEX:
            for base in ["index", *(f"worlds/{i}" for i in range(6))]:
                a, b = (
                    ("index/documents.jsonl", "index/content.bin")
                    if base == "index"
                    else (base + ".jsonl", base + ".bin")
                )
                tokens = np.frombuffer(load(b), dtype="<u2")
                pos = 0
                for r in rows(a):
                    check(r["split"] in ("train", "validation") and r["offset"] == pos)
                    end = pos + r["n"]
                    screen.add("5j_" + base.split("/")[0] + "_" + r["split"], r["text"], tokens[pos:end])
                    pos = end
                check(pos == len(tokens))
                print(base, pos, flush=True)
            for r in json.loads(load("replay/forward.json")):
                check(r["split"] in ("train", "validation"))
                screen.add("5j_forward_" + r["split"], r["text"], r["ids"])
            names = [f"books/{i}.jsonl" for i in range(6)]
        else:
            for k in ("train", "validation"):
                for r in rows(k + ".jsonl"):
                    screen.add("5l_" + k, r["text"], tok.encode(r["text"]))
            names = ["books.jsonl"]
        for name in names:
            for r in rows(name):
                if pin == INDEX:
                    check(r["split"] in ("train", "validation"))
                for rec in r["records"]:
                    screen.add(
                        ("5j_books_" + r["split"]) if pin == INDEX else "5l_books", rec["text"], tok.encode(rec["text"])
                    )
    return screen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "j", "l", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    s = scan(tokenizer(a.tokenizer), a.j, a.l)
    for key, data in (("flags", s.flagged), ("screen", s.result())):
        with (a.out / (key + ".json")).open("x") as f:
            json.dump(data, f, sort_keys=True)
    print(s.result())
