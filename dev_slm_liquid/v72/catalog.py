"""Materialize belief status from the durable, authorized journal before ranking.

The library is the sole durable state. A restart, revision or scope change replays
the currently visible events. No tensor or generated answer is published.
"""

import math
import re
from dataclasses import dataclass, replace

from dev_slm_liquid.v71.memory import contains, fields

CLAUSE = re.compile(
    r"(.+?)\s+(is located in|is inside|is on|is in|belongs to|points to|leads to|"
    r"is|are|has|have|means|uses|contains|requires|opens|links|owns|holds|needs|"
    r"connects|likes|lives in|works at|wears|drives|carries|controls|produces|makes|"
    r"supports|activates|matches|maps to)\s+(.+)",
    re.I,
)
ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)


@dataclass(frozen=True)
class Fact:
    context: tuple
    subject: tuple
    predicate: tuple
    obj: tuple
    # Half-open offsets in the unmodified source, including subword boundaries.
    slices: tuple
    explicit: bool


def locate(ids, term, start=0):
    return next((i for i in range(start, len(ids) - len(term) + 1) if ids[i : i + len(term)] == term), None)


def clean(text):
    return ARTICLE.sub("", text.strip(" .!?\t\r\n")).strip()


class Codec:
    def __init__(self, tokenizer, separator):
        self.tok = tokenizer
        self.separator = separator

    def canonical(self, ids):
        if self.tok is None:
            return tuple(i for i in ids if i >= 16 and i != 273)
        return tuple(self.tok.encode(self.tok.decode(list(ids), skip_special_tokens=True).strip(" .!?").casefold()))

    def parse(self, ids):
        # Structured records require no tokenizer. Match source spans before normalization.
        raw = fields(ids, self.separator)
        if raw:
            ctx, *parts = raw
            cursor = len(ctx) + 1 if ctx else 0
            spans = []
            for part in parts:
                a, b = cursor, cursor + len(part)
                cursor = b + 1
                while a < b and ids[a] == 273:
                    a += 1
                while b > a and ids[b - 1] == 273:
                    b -= 1
                spans.append((a, b))
            canonical = [self.canonical(ids[a:b]) for a, b in spans]
            if all(canonical):
                return Fact(self.canonical(ctx) if ctx else (), *canonical, tuple(spans), True)
            return None
        if self.tok is None or self.separator in ids:
            return None
        text = self.tok.decode(list(ids), skip_special_tokens=True).strip().rstrip(".!?")
        if any(c in text for c in ".!?;\n"):
            return None
        match = CLAUSE.fullmatch(text)
        if not match:
            return None
        s, r, o = match.groups()
        if re.match(r"^(not|never|no)\b", o, re.I) or re.search(r"\b(not|never)\b", s, re.I):
            return None
        spans = []
        canonical = []
        cursor = 0
        for part in (clean(s), r, clean(o)):
            term = tuple(self.tok.encode(part))
            a = locate(ids, term, cursor)
            if a is None or not term:
                return None
            cursor = a + len(term)
            spans.append((a, cursor))
            canonical.append(tuple(self.tok.encode(part.casefold())))
        return Fact((), *canonical, tuple(spans), False)


def revised(uid):
    _, marker, number = uid.rpartition("@")
    return bool(marker and number.isdigit() and int(number) > 1)


class Catalog:
    def __init__(self, book, prefix, codec):
        self.codec = codec
        self.prompt = codec.canonical(prefix)
        facts = {i: codec.parse(p.ids) for i, p in enumerate(book.pages)}
        # Replay only symbolic structure here. Dense keys, neural state and copying
        # are built later from eligible records. A trusted correction resets its key.
        latest = {}
        pending = {}
        contexts = set()
        switches = []
        surprises = []
        context = ()
        eligible = set()
        for p in book.pages:
            if p.event_time is not None and (p.event_time < 0 or not math.isfinite(p.event_time)):
                raise ValueError("Invalid observation time")
        ordered = sorted(
            range(len(book.pages)),
            key=lambda i: (book.pages[i].event_time or 0, revised(book.pages[i].uid), book.pages[i].uid),
        )
        for i in ordered:
            p, f = book.pages[i], facts[i]
            if f is None or p.event_time is None:
                eligible.add(i)
                continue
            if context != f.context:
                context = f.context
                switches.append(context)
            contexts.add(context)
            key = context, f.subject, f.predicate
            old = latest.get(key, [])
            if not old or revised(p.uid):
                latest[key] = [i]
                pending.pop(key, None)
            elif facts[old[-1]].obj == f.obj:
                old.append(i)
                pending.pop(key, None)
            else:
                # A second surprise about some other key cannot confirm this one.
                surprises.append(p.uid)
                previous = pending.get(key)
                if previous is not None and facts[previous].obj == f.obj:
                    latest[key] = [previous, i]
                    del pending[key]
                else:
                    pending[key] = i
        matches = [ctx for ctx in contexts if ctx and contains(self.prompt, ctx)]
        if len(matches) == 1 and context != matches[0]:
            context = matches[0]
            switches.append(context)
        for (ctx, _, _), group in latest.items():
            if ctx == context:
                eligible.update(group)
        active = sorted(eligible)
        self.book = replace(book, pages=tuple(book.pages[i] for i in active))
        self.facts = {j: facts[i] for j, i in enumerate(active) if facts[i]}
        self.pending = tuple(book.pages[i].uid for i in pending.values())
        self.switches = tuple(switches)
        self.conflicts = tuple(surprises)
        self.unsettled = {(s, r) for ctx, s, r in pending if ctx == context}
        self.context = context
        pending_indices = set(pending.values())
        self.status = {
            p.uid: "confirmed" if i in eligible else "pending" if i in pending_indices else "inactive"
            for i, p in enumerate(book.pages)
        }


def request(codec, prompt, facts, direction):
    """Get anchor and predicate words from visible input. Preserve repeated predicates."""
    anchors = set()
    for f in facts:
        if direction != "reverse":
            anchors.add(f.subject)
        if direction != "forward":
            anchors.add(f.obj)
    candidates = [a for a in anchors if contains(prompt, a)]
    if not candidates:
        return (), ()
    anchor = min(candidates, key=lambda a: (locate(prompt, a), -len(a), a))
    start = locate(prompt, anchor)
    suffix = prompt[start + len(anchor) :]
    if codec.tok:
        words = codec.tok.decode(list(suffix)).strip(" .?!|").split()
        suffix = tuple(codec.tok.encode(" ".join(words)))
    suffix = tuple(t for t in suffix if t != codec.separator and t != 273)
    if start and not suffix:
        # A visible predicate before the anchor, as in "what color is the button?"
        if codec.tok:
            # A missing requested property must not silently fall back to a different edge.
            before = codec.tok.decode(list(prompt[:start])).strip()
            question = re.fullmatch(r"(?:what|which) (.+?) (?:is|are)(?: the)?", before)
            if question:
                return anchor, tuple(codec.tok.encode(question.group(1)))
        matches = [f.predicate for f in facts if contains(prompt[:start], f.predicate)]
        if matches:
            suffix = min(matches, key=lambda r: (locate(prompt, r), -len(r), r))
    return anchor, suffix
