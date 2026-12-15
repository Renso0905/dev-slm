"""M9. Counterbalanced observations and ordinary next-token accounts of two independent paths."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from dev_slm.data.curriculum import FRAMES
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES, collect_entailment_lab_banned_words
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.association import evidence_groups

PREFIX, TARGET = 20, 24
# Ordinary descriptions of an ordered display. No evaluation questions or choice labels.
HEADINGS = (
    ("first to last", "last to first"),
    ("largest to smallest", "smallest to largest"),
    ("fastest to slowest", "slowest to fastest"),
    ("outside to inside", "inside to outside"),
    ("left to right", "right to left"),
)


@dataclass(frozen=True)
class Account:
    facts: tuple[str, ...]
    prefix: str
    text: str
    path: tuple[str, ...]


def variants(names, order, frame, reverse, style):
    """Hold the anchor, foil, description and observation order fixed across all switches."""
    start, other, mid, spare, end, foil = names
    hops = len(order) // 2
    if hops not in (1, 2) or sorted(order) != list(range(2 * hops)):
        raise ValueError("Expected one or two pairs of edges")
    heading = HEADINGS[frame][reverse]
    predicate = FRAMES[frame][0] if frame < 4 else "is left of"
    lead = (
        f"Reading from {heading}, I began at {start} and finished at",
        f"In the list from {heading}, the ends were {start} and",
        f"The strip from {heading} started with {start} and ended with",
    )[style]
    prefix = "We compared the two displays and copied the marks into a book. " + lead
    for switch in product((0, 1), repeat=hops):
        left, right = (spare, mid) if switch[0] else (mid, spare)
        edges = [(start, left), (other, right)]
        path = [start, left]
        if hops == 2:
            ends = (foil, end) if switch[1] else (end, foil)
            edges.extend(zip((mid, spare), ends, strict=True))
            path.append(ends[switch[0]])
        if reverse:
            edges = [(y, x) for x, y in edges]
        facts = tuple(f"{edges[i][0]} {predicate} {edges[i][1]}." for i in order)
        text = (
            f"{path[-1]}. I read the marks in order, {', '.join(path)}. "
            f"On the way back I saw {', '.join(reversed(path))}. "
            f"The record began with {start} and finished with {path[-1]}."
        )
        yield Account(facts, prefix, text, tuple(path))


def memory_spans(account, encode, mode, budget):
    """Both arms see the same tokens. Only the bound arm retains the correspondence."""
    rows = [tuple(encode(f)) for f in account.facts]
    if sum(map(len, rows)) > budget or len(set(map(len, rows))) != 1:
        raise ValueError("Expected equal-length observations fitting the memory budget")
    if mode == "roles":
        # Independent unordered columns. Neither row order nor adjacency can leak a match.
        return [tuple(sorted(col)) for col in zip(*rows, strict=True)]
    if mode != "bound":
        raise ValueError("Unknown M9 condition")
    store = TokenIdEpisodicStore(max_episodes=len(rows))
    for fact, row in zip(account.facts, rows, strict=True):
        store.add_episode(fact, row)
    groups = evidence_groups(store, store.all_episode_ids(), account.prefix, budget=budget)
    if len(groups) != 2 or any(len(g) * 2 != len(rows) for g in groups):
        raise ValueError("Incomplete binding")
    return [tuple(t for eid in g for t in store.get(eid).token_ids) for g in groups]


class Binding:
    def __init__(self, depths, seed, mode, tok, *, banned=None):
        if mode not in ("bound", "roles") or not depths or len(depths) % 4:
            raise ValueError("M9 requires bound or roles and a positive multiple of four steps")
        self.plan = {i for i in range(len(depths)) if i % 4 >= 2}
        self.seed, self.mode = seed, mode
        deny = collect_entailment_lab_banned_words() if banned is None else banned
        self.names = [
            w
            for w in _CANDIDATE_ENTITIES
            if w not in deny and len(tok.encode(w)) == 1 and extract_index_terms(w) == (w,)
        ]
        if len(self.names) < 6:
            raise ValueError("Need six safe single-token names")
        self.filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
        self.counts = Counter()
        self.exposure, self.packing = hashlib.sha256(), hashlib.sha256()
        self.batches = 0

    def batch(self, step, tok, targets, budget):
        if step not in self.plan or targets <= 0 or targets % (4 * TARGET):
            raise ValueError("Use complete groups on the designated M9 steps")
        rng = random.Random((self.seed << 32) + step)
        n = targets // TARGET
        scratch = TokenIdEpisodicStore(max_episodes=n * budget)
        windows, packed = [], []
        for _ in range(n // 4):
            hops = rng.choice((1, 2))
            # Fill four rows with two pairs or one quartet.
            for _ in range(2 // hops):
                names = rng.sample(self.names, 6)
                order = rng.sample(range(2 * hops), 2 * hops)
                frame, reverse, style = rng.randrange(len(HEADINGS)), rng.randrange(2), rng.randrange(3)
                for a in variants(names, order, frame, reverse, style):
                    if not self.filter.is_safe_document("\n".join((*a.facts, a.prefix + " " + a.text))):
                        raise ValueError("Unsafe M9 account")
                    spans = memory_spans(a, tok.encode, self.mode, budget)
                    pre, text = tok.encode(a.prefix)[-PREFIX:], tok.encode(a.text)[:TARGET]
                    if len(pre) != PREFIX or len(text) != TARGET or text[:1] != tok.encode(a.path[-1]):
                        raise ValueError("Invalid M9 token boundary")
                    windows.append(pre + text)
                    packed.append([[scratch.add_episode("", span) for span in spans]])
                    bag = sorted(t for span in spans for t in span)
                    self.exposure.update(np.asarray([*pre, *text, -1, *bag, -2], dtype="<i4").tobytes())
                    for span in spans:
                        self.packing.update(np.asarray([*span, -1], dtype="<i4").tobytes())
                    self.packing.update(b"|")
                    self.counts[f"{hops}_link"] += 1
                    self.counts["reverse"] += reverse
                    self.counts["memory_tokens"] += len(bag)
        self.batches += 1
        memory = pack_chunk_episodes(
            scratch, packed, chunk_size=PREFIX + TARGET + len(tok.reg_ids), k_mem=budget, pad_id=tok.pad_id
        )
        return np.asarray(windows, dtype=np.int64), memory

    def audit(self):
        return dict(
            mode=self.mode,
            batches=self.batches,
            rows=dict(self.counts),
            prefix=PREFIX,
            target=TARGET,
            exposure_sha256=self.exposure.hexdigest(),
            packing_sha256=self.packing.hexdigest(),
        )
