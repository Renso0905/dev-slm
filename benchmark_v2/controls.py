"""Public-only shortcut controls. No scorer keys or evaluation metadata cross this interface."""

import re
from collections import Counter
from dataclasses import replace

from .reference import pairs, reference, sections


def candidates(text):
    """Extract plausible response words using only the text of a section."""
    heading, sep, body = text.partition(". ")
    if not sep:
        return []
    k = heading.split()[-1]
    rows = pairs(body)
    if k in ("forecast", "arrival", "boarding", "witness"):
        return [row[-1] for row in rows]
    if k in ("original", "parallel"):
        return [rows[0][0], rows[0][-1]]
    if k == "contest":
        return [row[0] for row in rows]
    return []


def blind(records, length=None):
    """Assume a canonical goal, or select a branch by prompt length parity."""
    values = sorted({v for r in records for v in candidates(r)})
    if not values:
        return "unknown"
    if length is not None:
        return values[length % len(values)]
    return candidates(next(r for r in records if candidates(r)))[0]


def stale(view, archive):
    # An earlier public edition is supplied only to this control. Keep the current question.
    def old(text):
        return archive.get(text.split(". ", 1)[0], text)

    return reference(replace(view, records=tuple(map(old, view.records)), local=tuple(map(old, view.local))))


def shortcuts(view, n_ids, archive):
    records = (*view.records, *view.local)
    words = view.question.rstrip("?").split()
    focus = set(words[1:])
    matches = [r for r in records if r.startswith(words[0].rstrip(".") + " ") and candidates(r)]
    terminal = [r for r in matches if r.split(". ", 1)[0].split()[-1] in {"arrival", "forecast", "parallel", "contest"}]
    pool = terminal or matches
    names = [x for r in pool for x in candidates(r)]
    ordered = names or ["unknown"]
    tokens = re.findall(r"[a-zA-Z]+", " ".join(records))
    counts = Counter(tokens)

    def overlap(r):
        return len(focus.intersection(re.findall(r"[a-zA-Z]+", r)))

    lexical = max(pool, key=overlap, default="")
    return dict(
        first=ordered[0],
        last=ordered[-1],
        frequency=max(ordered, key=counts.get) if names else "unknown",
        nearest=next((candidates(r)[-1] for r in reversed(matches) if overlap(r)), ordered[-1]),
        lexical=candidates(lexical)[0] if lexical else "unknown",
        question_blind=blind(records),
        length_only=blind(records, n_ids),
        book_blind=words[-1],
        stale=stale(view, archive),
        copy_only=tokens[-1] if tokens else "unknown",
        fixed_branch=min(ordered),
        always_unknown="unknown",
    )


def edition(view):
    return {
        r.split(". ", 1)[0]: r
        for r in view.records
        if r.split(". ", 1)[0].split()[-1] in sections(view) and r.startswith(view.question.split(".", 1)[0] + " ")
    }
