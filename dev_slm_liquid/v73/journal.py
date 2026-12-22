"""Deterministic, scope-local context inference from the authorized observation log."""

import math
from collections import Counter
from dataclasses import dataclass, field, replace

from dev_slm_liquid.v71.memory import contains
from dev_slm_liquid.v72.catalog import revised

from .spec import Options


@dataclass
class Context:
    # Immutable row tuples make shallow forks safe, including per-key evidence counts.
    rows: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def confirm(self, key, indices, facts, reset=False):
        value = facts[indices[-1]].obj
        old = self.rows.get(key, ())
        same = old and facts[old[-1]].obj == value and not reset
        self.rows[key] = (old if same else ()) + tuple(indices)
        counts = Counter() if reset else self.counts.get(key, Counter()).copy()
        counts.update(facts[j].obj for j in indices)
        self.counts[key] = counts

    def fork(self):
        return Context(self.rows.copy(), self.counts.copy())


@dataclass
class Probe:
    candidate: Context | None
    value: tuple
    indices: tuple
    score: float
    start: int


class Timeline:
    """One explicit context. Track independent changes without joint confirmation."""

    def __init__(self, options):
        self.options = options
        self.slots = {0: Context()}
        self.active = 0
        self.next_id = 1
        self.pending = {}
        self.log = []
        self.clock = 0

    @property
    def current(self):
        return self.slots[self.active]

    def observe(self, i, p, facts):
        self.clock += 1
        for k, probe in list(self.pending.items()):
            if self.clock - probe.start >= 8:
                self.log.append(("expired", p.uid, self.active, probe.score))
                self.pending.pop(k)
        f = facts[i]
        key = f.subject, f.predicate
        branch = self.current
        old = branch.rows.get(key, ())
        prior = self.pending.get(key)
        if revised(p.uid):
            # An authoritative correction invalidates this key even in old contexts.
            for slot in self.slots.values():
                slot.confirm(key, (i,), facts, reset=True)
            self.pending.pop(key, None)
            self.log.append(("correct", p.uid, self.active, 0.0))
            return
        if not old or facts[old[-1]].obj == f.obj:
            if prior:
                self.log.append(("rollback", p.uid, self.active, prior.score))
                self.pending.pop(key)
            branch.confirm(key, (i,), facts)
            return
        counts = branch.counts[key]
        n = sum(counts.values())
        classes = max(2, len(counts) + int(f.obj not in counts))
        prob = (counts[f.obj] + 1) / (n + classes)
        inc = math.log(1 / (classes * prob)) if n >= 8 and self.options.surprise else 0.0
        if prior and prior.value != f.obj:
            self.log.append(("uncertain", p.uid, self.active, prior.score))
            self.pending.pop(key)
            prior = None
        rows = (*prior.indices, i) if prior else (i,)
        score = max(0.0, (prior.score if prior else 0.0) + inc)
        speculative = self.options.speculation and score > math.log(4)
        candidate = branch.fork() if speculative else None
        if candidate is not None:
            candidate.confirm(key, rows, facts, reset=True)
        self.pending[key] = Probe(candidate, f.obj, rows, score, prior.start if prior else self.clock)
        self.log.append(("probe" if speculative else "pending", p.uid, self.active, score))
        if len(rows) < (3 if speculative else 2):
            return
        if not (self.options.discovery and score > math.log(16)):
            branch.confirm(key, rows, facts, reset=True)
            self.pending.pop(key)
            self.log.append(("confirm", p.uid, self.active, score))
            return
        # Competing regimes require a consistent sampled alternative. Do not
        # restore a whole stale branch just because an unrelated key changed.
        fits = []
        if self.options.restoration:
            for j, slot in self.slots.items():
                history = slot.counts.get(key, Counter())
                size = sum(history.values())
                if j != self.active and size >= 8 and facts[slot.rows[key][-1]].obj == f.obj:
                    fits.append((math.log(2 * (history[f.obj] + 1) / (size + 2)) * len(rows), j))
        fits.sort(reverse=True)
        if fits and (len(fits) == 1 or fits[0][0] - fits[1][0] > 0.15) and fits[0][0] > 0:
            # Other unresolved observations belong to the departing history.
            self.pending.clear()
            self.active = fits[0][1]
            self.current.confirm(key, rows, facts)
            action = "restore"
        elif fits:
            self.log.append(("uncertain", p.uid, self.active, score))
            return
        else:
            if len(self.slots) >= 8:
                del self.slots[next(k for k in self.slots if k != self.active)]
            self.active = self.next_id
            self.next_id += 1
            if candidate is None:
                candidate = branch.fork()
                candidate.confirm(key, rows, facts, reset=True)
            self.slots[self.active] = candidate
            action = "split"
        self.pending.pop(key, None)
        self.log.append((action, p.uid, self.active, score))


class Catalog:
    """Only confirmed eligible rows can enter the index, soft reranker or liquid cell."""

    def __init__(self, book, prefix, codec, options=Options()):
        self.codec = codec
        self.prompt = codec.canonical(prefix)
        self.timelines = {}
        facts = {i: codec.parse(p.ids) for i, p in enumerate(book.pages)}
        eligible = set()
        explicit = ()
        switches = []
        for p in book.pages:
            if p.event_time is not None and (not math.isfinite(p.event_time) or p.event_time < 0):
                raise ValueError("Invalid observation time")
        order = sorted(
            range(len(book.pages)),
            key=lambda i: (book.pages[i].event_time or 0, revised(book.pages[i].uid), book.pages[i].uid),
        )
        for i in order:
            p, f = book.pages[i], facts[i]
            if f is None or (p.event_time is None and not f.context):
                eligible.add(i)
                continue
            if explicit != f.context:
                explicit = f.context
                switches.append(explicit)
            timeline = self.timelines.setdefault(explicit, Timeline(options))
            if p.event_time is not None:
                timeline.observe(i, p, facts)
        matches = [c for c in self.timelines if c and contains(self.prompt, c)]
        if len(matches) == 1 and explicit != matches[0]:
            explicit = matches[0]
            switches.append(explicit)
        line = self.timelines.get(explicit, Timeline(options))
        eligible.update(i for i, f in facts.items() if f and f.context == explicit and book.pages[i].event_time is None)
        for group in line.current.rows.values():
            eligible.update(group)
        self.context = (explicit, line.active)
        self.switches = tuple(switches)
        self.events = tuple(line.log)
        self.unsettled = set(line.pending)
        self.pending = tuple(book.pages[i].uid for probe in line.pending.values() for i in probe.indices)
        tentative = set(self.pending)
        self.status = {
            p.uid: "confirmed" if i in eligible else "pending" if p.uid in tentative else "inactive"
            for i, p in enumerate(book.pages)
        }
        self.conflicts = tuple(uid for name, uid, _, _ in line.log if name in ("pending", "probe"))
        active = sorted(eligible)
        self.book = replace(book, pages=tuple(book.pages[i] for i in active))
        self.facts = {j: facts[i] for j, i in enumerate(active) if facts[i]}
        # Check ambiguity even when the pack can only fit one of two visible alternatives.
        self.alternatives = {}
        for f in self.facts.values():
            for rev, a, b in ((0, f.subject, f.obj), (1, f.obj, f.subject)):
                self.alternatives.setdefault((rev, a, f.predicate), set()).add(b)
                self.alternatives.setdefault((rev, a, ()), set()).add(b)
