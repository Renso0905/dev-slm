"""Scope first, then resolve external lexical families and atomic revisions."""

import math
import re
from dataclasses import replace

from dev_slm_liquid.v71.memory import contains
from dev_slm_liquid.v72.catalog import revised
from dev_slm_liquid.v73.journal import Timeline as BaseTimeline
from dev_slm_liquid.v74.journal import lexical_pages, parse

from .spec import Options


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
            for k, probe in list(self.pending.items()):
                if self.clock - probe.start >= 8:
                    self.log.append(("expired", p.uid, self.active, probe.score))
                    self.pending.pop(k)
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
