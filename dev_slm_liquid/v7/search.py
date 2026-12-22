"""Exact scoped search for a local development library. No global corpus statistics."""

import json
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from torch.nn import functional as F

from dev_slm.memory.library import MemoryManager, Scope


@dataclass(frozen=True)
class Passage:
    uid: str
    ids: tuple[int, ...]
    origin: str
    event_time: int | None = None


@dataclass(frozen=True)
class Book:
    pages: tuple[Passage, ...] = ()
    scope: Scope | None = None
    revision: int = 0

    def __post_init__(self):
        if any(not 0 < len(p.ids) <= 256 or min(p.ids) < 0 for p in self.pages):
            raise ValueError("Expected intact passages of 1 to 256 tokens")
        if len(set(p.uid for p in self.pages)) != len(self.pages):
            raise ValueError("Duplicate record ID")

    @property
    def version(self):
        return sha256(repr(self).encode()).hexdigest()

    @classmethod
    def visible(cls, library: MemoryManager, scope: Scope):
        version = library.revision
        where, params = library._where(scope)
        rows = library.db.execute(
            "SELECT s.* FROM spans s WHERE " + where + " ORDER BY s.start,s.namespace,s.key", params
        )
        pages = []
        for row in rows:
            # Avoid one additional catalog query per passage. Only the scoped
            # document ID is needed here, never a global duplicate count.
            if sha256(row["ids"].encode()).hexdigest() != row["hash"]:
                raise ValueError("Invalid record digest")
            uid = f"{row['namespace']}/{row['key']}@{row['version']}"
            ids = tuple(json.loads(row["ids"]))
            origin = json.loads(row["payload"])["document"]
            pages.append(Passage(uid, ids, origin, row["start"] if row["kind"] == "episodic" else None))
        if version != library.revision:
            raise ValueError("Library changed while reading")
        return cls(tuple(pages), scope, version)


class Index:
    """One request, one scoped snapshot. Keys are detached, live scoring stays differentiable."""

    def __init__(self, book, keys):
        self.pages = book.pages
        self.keys = F.normalize(keys.detach().float(), dim=-1).cpu()
        self.counts = [Counter(p.ids) for p in self.pages]
        self.df = Counter(t for row in self.counts for t in row)
        self.mean = sum(len(p.ids) for p in self.pages) / max(1, len(self.pages))

    def fetch(self, terms, q):
        n = len(self.pages)

        def bm(i):
            row = self.counts[i]
            k = 1.2 * (0.25 + 0.75 * len(self.pages[i].ids) / self.mean)
            return sum(math.log((n + 1) / (self.df[t] + 0.5)) * 2.2 * row[t] / (row[t] + k) for t in terms if t in row)

        dense = (self.keys @ F.normalize(q.detach().float(), dim=-1).cpu()).tolist()
        lexical = list(map(bm, range(n)))

        def top(scores):
            return sorted(range(n), key=lambda i: (-scores[i], self.pages[i].uid))[:16]

        return tuple(dict.fromkeys([i for i in top(lexical) if lexical[i] > 0] + top(dense)))


def pack(book, candidates, scores, budget):
    order = sorted(
        zip(candidates, scores.detach().float().tolist(), strict=True), key=lambda x: (-x[1], book.pages[x[0]].uid)
    )
    chosen = []
    for i, _ in order:
        size = len(book.pages[i].ids)
        if size <= budget and len(chosen) < 8:
            chosen.append(i)
            budget -= size
    return tuple(chosen)


def grouping(pages):
    keys = [(p.origin, p.ids) if p.origin else p.uid for p in pages]
    freq = Counter(keys)
    return [math.log(freq[k]) for k in keys]
