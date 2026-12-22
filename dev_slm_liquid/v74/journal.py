"""Scope first, then resolve external lexical families and atomic revisions."""

import math
import re
from dataclasses import replace

from dev_slm_liquid.v71.memory import contains
from dev_slm_liquid.v72.catalog import Fact, clean, locate, revised
from dev_slm_liquid.v73.journal import Timeline as BaseTimeline

from .spec import Options


class Timeline(BaseTimeline):
    def observe(self, i, p, facts):
        super().observe(i, p, facts)
        key = (facts[i].subject, facts[i].predicate)
        if not self.options.complementary or key not in self.pending:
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
                if k[0] == key[0] and k in self.current.rows and facts[self.current.rows[k][-1]].obj == target
            ]
            if len(alternatives) != 1:
                return
            cursor = alternatives[0]
        if cursor == key and len(chain) > 1:
            for k in chain:
                self.current.confirm(k, self.pending.pop(k).indices, facts, reset=True)
            self.log.append(("complement", p.uid, self.active, float(len(chain))))


def lexical_pages(book, codec, options):
    """Reserved lexicon namespace. Aliases are never answer pages."""
    mapping = {}
    pages = []
    for page in book.pages:
        namespace = page.uid.partition("/")[0].split(".")[-1]
        if namespace != "lexicon":
            pages.append(page)
            continue
        if not options.families:
            continue
        f = codec.parse(page.ids)
        if (
            not f
            or f.context
            or not codec.tok
            or page.event_time is not None
            or codec.tok.decode(list(f.predicate)) != "family"
        ):
            raise ValueError("Expected a scoped alias|family|predicate record")
        if f.subject in mapping and mapping[f.subject] != f.obj:
            raise ValueError("Ambiguous predicate family")
        mapping[f.subject] = f.obj
    for k in mapping:
        value = k
        visited = set()
        while value in mapping:
            if value in visited:
                raise ValueError("Cyclic predicate family")
            visited.add(value)
            value = mapping[value]
        mapping[k] = value
    return replace(book, pages=tuple(pages)), mapping


def parse(codec, ids, lexicon):
    f = codec.parse(ids)
    if f:
        return replace(f, predicate=lexicon.get(f.predicate, f.predicate))
    if not lexicon or codec.separator in ids:
        return None
    tok = codec.tok
    text = tok.decode(list(ids), skip_special_tokens=True).strip().rstrip(".!")
    if re.search(r"[.?!;\n]|\b(no|never|not|if|or)\b", text, re.I):
        return None
    for term in sorted(set(lexicon) | set(lexicon.values()), key=lambda t: (-len(t), t)):
        word = tok.decode(list(term))
        match = re.fullmatch(r"(.+?)\s+(" + re.escape(word) + r")\s+(.+)", text, re.I)
        if not match:
            continue
        parts = []
        slices = []
        cursor = 0
        for j, name in enumerate(match.groups()):
            piece = tuple(tok.encode(clean(name) if j != 1 else name))
            start = locate(ids, piece, cursor)
            if start is None or not piece:
                return None
            cursor = start + len(piece)
            slices.append((start, cursor))
            parts.append(codec.canonical(piece))
        return Fact((), parts[0], lexicon.get(term, term), parts[2], tuple(slices), False)
    return None


class Catalog:
    """Only confirmed eligible rows can enter the index, soft reranker or liquid cell."""

    def __init__(self, book, prefix, codec, options=Options()):
        self.codec = codec
        book, self.lexicon = lexical_pages(book, codec, options)
        self.prompt = codec.canonical(prefix)
        self.timelines = {}
        facts = {i: parse(codec, p.ids, self.lexicon) for i, p in enumerate(book.pages)}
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
