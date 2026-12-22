"""Scope first, then resolve external lexical families and atomic revisions."""

import math
import re
from collections import Counter
from dataclasses import replace

from dev_slm_liquid.v71.memory import contains
from dev_slm_liquid.v72.catalog import revised
from dev_slm_liquid.v73.journal import Context, Probe
from dev_slm_liquid.v74.journal import lexical_pages, parse

from .spec import Options


class BaseTimeline:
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


class Timeline(BaseTimeline):
    def __init__(self, options, codec):
        super().__init__(options)
        self.groups = {predicate: group for group in options.coupled for predicate in group}
        self.codec = codec

    def label(self, predicate):
        return self.codec.tok.decode(list(predicate)) if self.codec.tok else predicate

    def observe(self, i, p, facts):
        f = facts[i]
        label = self.label(f.predicate)
        if label in self.options.multiple:
            # Catalog input is already version filtered. Distinct live records coexist.
            self.clock += 1
            key = f.subject, f.predicate
            self.current.rows[key] = (*self.current.rows.get(key, ()), i)
            return

        super().observe(i, p, facts)
        key = (facts[i].subject, facts[i].predicate)
        if not self.options.complementary or key not in self.pending or label not in self.groups:
            return
        # Only a closed, unambiguous permutation of previous outcomes is
        # evidence of a joint change. Independent attributes cannot vote.
        chain = []
        cursor = key
        while cursor not in chain:
            chain.append(cursor)
            target = self.pending[cursor].value
            alternatives = [
                k
                for k in self.pending
                if k[0] == key[0]
                and k in self.current.rows
                and self.label(k[1]) in self.groups[label]
                and facts[self.current.rows[k][-1]].obj == target
            ]
            if len(alternatives) != 1:
                return
            cursor = alternatives[0]
        if cursor == key and len(chain) > 1:
            for k in chain:
                self.current.confirm(k, self.pending.pop(k).indices, facts, reset=True)
            self.log.append(("complement", p.uid, self.active, float(len(chain))))


class Catalog:
    """Only confirmed eligible rows can enter the index, soft reranker or liquid cell."""

    def __init__(self, book, prefix, codec, options=Options()):
        self.codec = codec
        book, self.lexicon = lexical_pages(book, codec, options)
        self.prompt = codec.canonical(prefix)
        self.timelines = {}
        facts = {}
        for i, page in enumerate(book.pages):
            f = parse(codec, page.ids, self.lexicon)
            if f and not f.explicit and codec.tok:
                text = codec.tok.decode(list(page.ids))
                if re.search(r"\b(?:or|if|maybe|never|not|no|nobody|possibly)\b", text, re.I):
                    f = None
            # A leading decimal point must survive the text codec's punctuation stripping.
            if f and f.explicit and codec.tok:
                a, b = f.slices[2]
                value = codec.tok.decode(list(page.ids[a:b])).strip()
                if value.startswith("."):
                    f = replace(f, obj=tuple(codec.tok.encode(value.casefold())))
            # Scope and dictionary resolution happen before the conflict index.
            if f and codec.tok and codec.tok.decode(list(f.predicate)) == "is located in":
                f = replace(f, predicate=tuple(codec.tok.encode("is in")))
            facts[i] = f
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
            timeline = self.timelines.setdefault(explicit, Timeline(options, codec))
            if p.event_time is not None:
                timeline.observe(i, p, facts)
        matches = [c for c in self.timelines if c and contains(self.prompt, c)]
        if len(matches) == 1 and explicit != matches[0]:
            explicit = matches[0]
            switches.append(explicit)
        line = self.timelines.get(explicit, Timeline(options, codec))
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
        self.predicates = {}
        for f in self.facts.values():
            for rev, a, b in ((0, f.subject, f.obj), (1, f.obj, f.subject)):
                self.predicates.setdefault((rev, a), set()).add(f.predicate)
                self.alternatives.setdefault((rev, a, f.predicate), set()).add(b)
                self.alternatives.setdefault((rev, a, ()), set()).add(b)

    def unique(self, start, suffix, mode, options):
        """Bounded veto on the eligible graph. Never inject a discovered endpoint."""
        pending = set(self.unsettled)
        frontier = {(start, suffix)}
        ends = set()
        for depth in range(options.rounds):
            rev = (options.directions[depth] if depth < len(options.directions) else mode) == "reverse"
            later = set()
            for node, rest in frontier:
                for predicate in self.predicates.get((rev, node), ()):
                    if rest[: len(predicate)] != predicate:
                        continue
                    tail = rest[len(predicate) :]
                    destinations = self.alternatives[rev, node, predicate]
                    if len(destinations) > options.branches:
                        return False
                    for end in destinations:
                        if ((end if rev else node), predicate) in pending:
                            return False
                        if tail:
                            later.add((end, tail))
                        else:
                            ends.add(end)
                        if len(ends) > 1 or len(later) > options.branches:
                            return False
            frontier = later
            if not frontier:
                break
        return not frontier and len(ends) == 1
