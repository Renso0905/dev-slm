"""Retired public revision. Every extension stays grouped with its original situation."""

from dataclasses import replace

from benchmark_v2 import forms as old

VERSION = "public-16-v3"
SIX = old.SIX
CORE = old.TURNS
ADDED = ("agreement", "harmless", "duplicate", "signal_a", "signal_b")
choices = old.choices


def worlds():
    for w in old.worlds():
        # Cross answer branch and order-only perturbation within each operation.
        if old.solve(w) != choices(w)[w.number % 2]:
            w = w.changed(0)
        yield w


def turns(w):
    extra = ADDED + (("reality",) if w.op == "perspective" else ())
    return CORE + tuple(("fixed_library", v) for v in extra)


def period(w):
    return ("May", "June")[(w.number // 2 + w.number) % 2]


def opposite(month):
    return {"May": "June", "June": "May"}[month]


def statement(w, j, style):
    """Predicate changes can reverse an answer without moving the names."""
    header = f"{w.title} {w.fields[j]}. "
    if w.op == "role_analogy" and w.fields[j] != "alias":
        names = w.names[:2] if j == 0 else w.names[-2:]
        order = style[0 if j == 0 else 1]
        predicate = ("taught", "learned from")[order ^ w.bits[j]]
        return header + f"{names[order]} {predicate} {names[1 - order]}."
    if j == 0 and w.op in ("composition", "perspective"):
        x, y = old.columns(w)[:2]
        verbs = ("chose", "refused") if w.op == "composition" else ("heard only", "missed")
        order = style[0]
        predicate = verbs[w.bits[0] ^ style[1]]
        return header + " ".join(f"{x[k]} {predicate} {y[k ^ style[1]]}." for k in (order, 1 - order))
    return old.sentence(w, j)


def styles(w):
    # All four voice pairs across analogy situations. Keep argument order fixed within edits.
    return (w.number % 2 ^ w.bits[0], (w.number // 2) % 2 ^ w.bits[-1])


def dated(line, month, second=False):
    title, body = line.split(". ", 1)
    tag = "Also " if second else ""
    return f"{title}. {month} {tag}{body}"


def trial(base, access, v, style=None):
    if (access, v) not in turns(base):
        raise ValueError("Unknown public trial")
    regular = v if v in SIX or v in ("direct_lookup", "local", "decoy", "no_source") else "search"
    if v == "scope":
        regular = "decoy"
    t = old.trial(base, access, regular)
    w = t.world
    style = styles(base) if style is None else style
    month = period(w)
    gap = w.number % w.depth
    required = set(t.required)
    result = t.expected
    cards = []
    local = []

    def fact(z, j):
        return statement(z, j, style)

    for c in t.cards:
        if c.key.startswith("r"):
            j = int(c.key[1:])
            z = base if v == "rule" and j == w.depth - 1 and c.version == 1 else w
            when = opposite(month) if j == gap and v in ("missing", "restored") else month
            layout = style
            if when != month and w.number % 2:
                z = z.changed(j)
                if j == 0 and w.op in ("composition", "perspective"):
                    layout = (style[0], 1 - style[1])
                if w.op == "role_analogy" and w.fields[j] != "alias":
                    layout = (1 - style[0], style[1]) if not j else (style[0], 1 - style[1])
            c = replace(c, text=dated(statement(z, j, layout), when))
        elif c.key == "d0":
            c = replace(c, text=dated(c.text, opposite(month) if v == "harmless" else month))
        cards.append(c)
    if v == "scope":
        cards.extend(old.Card(f"r{j}", dated(fact(w, j), month), denied=True) for j in range(w.depth))
    if v == "local":
        local = [dated(fact(w, w.fields.index(line.split(".")[0].split()[1])), month) for line in t.local]
    if v == "missing":
        result = "need " + w.fields[gap]
    if v == "restored":
        local = [dated(fact(w, gap), month)]
    if v in ("agreement", "conflict", "duplicate"):
        # Parallel reports have different bytes to survive the library's exact deduplication.
        j = w.depth - 1 if w.op == "functional_transfer" else 0
        z = w if v == "agreement" else w.changed(j)
        # Keep the predicate and length fixed across the two accounts. Swap participants instead.
        layout = style
        if v != "agreement" and w.op in ("composition", "perspective"):
            layout = (style[0], 1 - style[1])
        if v != "agreement" and w.op == "role_analogy":
            layout = (1 - style[0], style[1])
        when = opposite(month) if v == "duplicate" else month
        rival = old.Card("rival", dated(statement(z, j, layout), when, True))
        cards.append(rival)
        required.add(rival.uid)
        if v == "conflict":
            result = "conflict"
    if v in ("signal_a", "signal_b"):
        if signals(w, v)[0] != signals(w, v)[1]:
            result = next(x for x in choices(w) if x != result)
    q = t.question.replace("Who plays the same role as ", "Who corresponds to ")
    return replace(
        t, variant=v, question=q, cards=tuple(cards), local=tuple(local), expected=result, required=frozenset(required)
    )


def signals(w, v):
    first = (w.number // 2) % 2
    second = w.number % 2
    if v == "signal_b":
        if (w.number // 4 + w.number) % 2:
            first ^= 1
        else:
            second ^= 1
    return ("Sun", "Red")[first], ("Sun", "Red")[second]


def panel():
    bundles = []
    for w in worlds():
        for a, v in turns(w):
            if v == "restored":
                continue
            group = [trial(w, a, v)]
            if v == "missing":
                group.append(trial(w, a, "restored"))
            bundles.append(group)
    old.rng(VERSION, "shuffle").shuffle(bundles)
    return tuple(t for group in bundles for t in group)
