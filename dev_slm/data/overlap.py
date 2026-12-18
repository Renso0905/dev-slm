"""Document and reserved-book overlap diagnostics. No sealed worlds."""

import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from dev_slm.data.corpus import lines
from dev_slm.data.development_sources import normalize
from dev_slm.tokenizer import DevelopmentalTokenizer


def grams(text):
    words = normalize(text).split()
    return {hash(t) for t in zip(words, words[1:], words[2:])} or {hash(tuple(words))}


def spans(ids):
    if len(ids) < 32:
        return []
    weights = np.arange(32, dtype=np.uint64)
    return (np.lib.stride_tricks.sliding_window_view(ids, 32) @ np.power(np.uint64(131), weights)).tolist()


def documents(root, validation):
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    data = np.memmap(root / "index/content.bin", mode="r", dtype="<u2")
    for d in lines(root / "index/documents.jsonl"):
        if (d["split"] == "validation") != validation:
            continue
        yield d["provider"], d["text"], data[d["offset"] : d["offset"] + d["n"]]
    for d in json.loads((root / "replay/forward.json").read_bytes()):
        if (d["split"] == "validation") == validation:
            yield "replay", d["text"], np.array(d["ids"], dtype="<u2")
    for n in range(6):
        data = np.memmap(root / f"worlds/{n}.bin", mode="r", dtype="<u2")
        for d in lines(root / f"worlds/{n}.jsonl"):
            if (d["split"] == "validation") != validation:
                continue
            yield "generated", d["text"], data[d["offset"] : d["offset"] + d["n"]]
        seen = set()
        for book in lines(root / f"books/{n}.jsonl"):
            if (book["split"] == "validation") != validation:
                continue
            for rec in book["records"]:
                if rec["text"] in seen:
                    continue
                seen.add(rec["text"])
                yield "book", rec["text"], np.array(tok.encode(rec["text"]), dtype="<u2")


def check(root):
    books = set()
    a = set()
    b = set()
    c = set()
    prefix = collections.defaultdict(list)
    allg = []
    counts = collections.Counter()
    issues = collections.Counter()
    for val in [True, False]:
        for k, text, seq in documents(root, val):
            counts[k + " " + str(val)] += 1
            token = hashlib.sha256(seq.tobytes()).digest()
            raw = hashlib.sha256(normalize(text).encode()).digest()
            if k == "book" and not val and token in books:
                continue
            if k == "book" and not val:
                books.add(token)
            if raw in a:
                issues[k + " normalized"] += 1
            if token in b:
                issues[k + " ids"] += 1
            a.add(raw)
            b.add(token)
            g = grams(text)
            keys = sorted(g)[: len(g) // 5 + 1]
            if val:
                c.update(spans(seq))
                for key in keys:
                    prefix[key].append(len(allg))
                allg.append(g)
            else:
                if not c.isdisjoint(spans(seq)):
                    issues[k + " 32-token"] += 1
                for j in {
                    j
                    for key in keys
                    for j in prefix.get(key, ())
                    if 5 * min(len(g), len(allg[j])) >= 4 * max(len(g), len(allg[j]))
                }:
                    if 9 * len(g & allg[j]) >= 4 * (len(g) + len(allg[j])):
                        issues[k + " trigram"] += 1
                        break
            if len(a) % 25000 == 0:
                print(len(a), issues)
    print(counts, issues)
    (root / "audit/cross.json").write_text(
        json.dumps(
            dict(records=counts, flags=issues, validation_spans=len(c), unique_normalized=len(a), unique_ids=len(b)),
            indent=2,
        )
    )


if __name__ == "__main__":
    import sys

    check(Path(sys.argv[1]))
