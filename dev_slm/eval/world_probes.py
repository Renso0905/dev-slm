"""Private scoring keys and public inputs for the developmental battery."""

from __future__ import annotations

from dataclasses import dataclass, replace

from dev_slm.data.worlds import Book, World, WorldGenerator, check_text
from dev_slm.memory.library import Record

UNKNOWN = "unknown"
DOSES = (0, 1, 2, 4, 8, 16)
PRIMARY = ("original", "binding", "goal", "order")


@dataclass(frozen=True)
class Request:
    """Only this view crosses the boundary into generation or retrieval."""

    book: Book
    query: str
    context: str = ""

    def __post_init__(self):
        check_text(self.context + "\n" + self.query)

    @property
    def prompt(self):
        return (
            (self.context + "\n" if self.context else "")
            + "Give one answer. If the evidence is insufficient or conflicting, say unknown.\n"
            + self.query
            + "\nAnswer:"
        )


@dataclass(frozen=True)
class Probe:
    family: str
    variant: str
    request: Request
    options: tuple[str, ...]
    expected: str
    supports: tuple[frozenset[str], ...] = ()
    condition: str = "normal"

    def __post_init__(self):
        if self.expected != UNKNOWN and self.expected not in self.options:
            raise ValueError("Unscorable action")
        ids = {r.uid for r in self.request.book.records}
        if any(not s <= ids for s in self.supports):
            raise ValueError("Evidence key outside this book")


def solve(w: World):
    """Join observed bindings, semantic entries and the requested procedure by value."""
    traits = {name: w.domain.traits[i ^ w.property_map] for i, name in enumerate(w.classes)}
    needed = w.domain.traits[w.goal ^ w.rule]
    paths = []
    for i, tag in enumerate(w.names):
        kind = w.classes[i ^ w.binding]
        if traits[kind] == needed:
            paths.append(
                (
                    tag,
                    frozenset(
                        {f"scene/{i}@{w.scope.edition}", f"facts/{w.classes.index(kind)}@1", f"manual/{w.goal}@1"}
                    ),
                )
            )
    if len(paths) != 1:
        raise ValueError("Ambiguous world")
    return paths[0]


def primary(w: World):
    for variant in PRIMARY:
        v = w.change(variant)
        expected, path = solve(v)
        yield Probe("primary", variant, Request(v.book(), v.query), v.names, expected, (path,))


GOAL_EDITS = ("base", "binding", "property_map", "rule")


def goal_use(w: World):
    """Each evidence link and the requested goal must matter with ranking removed."""
    # A separate placement from the operational trials. Never sort by relevance.
    base = replace(w, order=w.order[::-1])
    for change in GOAL_EDITS:
        book = base if change == "base" else replace(base, **{change: 1 - getattr(base, change)})
        for j in (0, 1):
            v = replace(book, goal=book.goal ^ j)
            answer, path = solve(v)
            yield Probe("goal_use", f"{change}_{j}", Request(v.book(), v.query), v.names, answer, (path,), "supplied")


def controls(w: World):
    base = next(primary(w))
    book = base.request.book
    yield replace(base, family="evidence", variant="supplied", condition="supplied")
    # Show exactly the same question without any of its support.
    for condition in ("none", "irrelevant", "missing", "conflict"):
        if condition == "none":
            records = ()
        elif condition == "irrelevant":
            records = tuple(
                Record("decoy", str(i), r.collection, f"The {w.domain.noun} tag {i} was seen at noon.", "unrelated")
                for i, r in enumerate(book.records)
            )
        elif condition == "missing":
            records = tuple(r for r in book.records if r.collection != "episodic")
        else:
            alternate = w.change("binding").book()
            records = book.records + tuple(
                replace(r, namespace="rival", version=1) for r in alternate.records if r.collection == "episodic"
            )
        req = replace(base.request, book=Book(w.scope, records))
        yield Probe("evidence", condition, req, w.names, UNKNOWN, condition=condition)
    yield replace(
        base, family="transfer", variant="wording", request=replace(base.request, query=w.change("wording").query)
    )
    # A bijection changes only surface forms. Keep all graph roles and goals fixed.
    renamed = replace(w, names=tuple(name + "li" for name in w.names))
    yield replace(next(primary(renamed)), family="transfer", variant="renamed")
    decoy = Record(
        "other",
        "0",
        "episodic",
        f"The {w.domain.noun} tag for {w.domain.goals[w.goal]} was discussed at noon.",
        "other",
    )
    distracted = Book(w.scope, (decoy, *book.records))
    yield replace(base, family="transfer", variant="keyword", request=replace(base.request, book=distracted))
    # The only evidence is local prose, ineligible for pointer copying.
    prose = " ".join(r.text for r in book.records)
    for delay in (0, 8):
        req = Request(Book(w.scope, ()), w.query, prose + " We waited for a moment." * delay)
        yield Probe("transfer", f"local_{delay}", req, w.names, base.expected)


def _records(w, rows):
    return Book(w.scope, tuple(Record("notes", str(i), kind, text, "log") for i, (kind, text) in enumerate(rows)))


def _support(*indices):
    return (frozenset(f"notes/{i}@1" for i in indices),)


def bindings(g: WorldGenerator, domain: int, index: int):
    w = g.world(domain, index)
    labels = g.names(domain, index, 5, 4 + (index % 4) * 2)
    owners = g.names(domain, index, 5)
    shuffle = g.rng(domain, index, "bindings")
    for count in (1, 2, 5):
        for swap in range(min(count, 2)):
            pairs = [(owner, labels[i ^ swap] if i < 2 else labels[i]) for i, owner in enumerate(owners[:count])]
            shuffle.shuffle(pairs)
            book = _records(w, [("episodic", f"{name} keeps {label}.") for name, label in pairs])
            for subject in range(min(count, 2)):
                owner = owners[subject]
                pos = next(i for i, row in enumerate(pairs) if row[0] == owner)
                cue = f"Given {owners[0]} and {owners[1]} together, what" if count > 1 else "What"
                req = Request(book, f"{cue} does {owner} keep?")
                yield Probe(
                    f"binding_{count}", f"{swap}_{subject}", req, labels[: max(2, count)], pairs[pos][1], _support(pos)
                )


def relations(g: WorldGenerator, domain: int, index: int):
    """A shared anchor has competing paths. Flipping either edge changes the selected endpoint."""
    w = g.world(domain, index)
    a, b, c, d, e, f, h = g.names(domain, index, 7)
    rng = g.rng(domain, index, "relations")
    # Strict orders are invertible. Rows are stated in one direction only.
    for frame, forward, backward in (
        ("rank", "outranks", "ranks below"),
        ("time", "precedes", "follows"),
        ("space", "is left of", "is right of"),
    ):
        # A disconnected path supplies another source and sink. The same
        # anchor is queried in both directions before and after reversal.
        for flip in (0, 1):
            first, last = (a, b) if flip else (b, a)
            edges = [(first, c), (c, last), (d, e), (e, f)]
            rng.shuffle(edges)
            book = _records(w, [("episodic", f"{x} {forward} {y}.") for x, y in edges])
            for cue, answer, edge in ((forward, first, (first, c)), (backward, last, (c, last))):
                yield Probe(
                    "inverse_" + frame,
                    f"{flip}_{cue}",
                    Request(book, f"Which item {cue} {c}?"),
                    (a, b, d, f),
                    answer,
                    _support(edges.index(edge)),
                )
            for cue, answer, edge in ((forward, d, (d, e)), (backward, f, (e, f))):
                yield Probe(
                    "inverse_" + frame,
                    f"other{flip}_{cue}",
                    Request(book, f"Which item {cue} {e}?"),
                    (a, b, d, f),
                    answer,
                    _support(edges.index(edge)),
                )
    # Equal-length disjoint paths. Rewire one layer while preserving every
    # subject/object count and both candidate endpoints in each paired book.
    nodes = list(g.names(domain, index, 8))
    for depth in (2, 3):
        for inverse, relation in enumerate(("outranks", "ranks below")):
            rng.shuffle(nodes)
            layers = [nodes[j : j + 2] for j in range(0, 2 * (depth + 1), 2)]
            cut = rng.randrange(depth)
            anchor = rng.randrange(2)
            positions = rng.sample(range(2 * depth), 2 * depth)
            query = f"Which end tag {relation} {layers[0][anchor]}?"
            if inverse:
                query += " Use the outranks records."
            for flip in (0, 1):
                pairs = []
                for j in range(depth):
                    for slot in range(2):
                        edge = (layers[j][slot], layers[j + 1][slot ^ (flip if j == cut else 0)])
                        pairs.append(edge if inverse else edge[::-1])
                edges = [pairs[i] for i in positions]
                book = _records(w, [("episodic", f"{x} outranks {y}.") for x, y in edges])
                for side in (anchor, 1 - anchor):
                    used = [positions.index(2 * j + (side ^ (flip if j > cut else 0))) for j in range(depth)]
                    yield Probe(
                        f"links_{depth}",
                        f"{flip}_{relation}_{side}",
                        Request(book, query.replace(layers[0][anchor] + "?", layers[0][side] + "?")),
                        tuple(layers[-1]),
                        layers[-1][side ^ flip],
                        _support(*used),
                    )
    # Bridge and goal switches within one group, with no answer-bearing record order.
    placement = rng.sample(range(4), 4)
    for swap in (0, 1):
        for doors in (0, 1):
            notes = [
                ("episodic", f"{a} carries {(d, e)[swap]}."),
                ("episodic", f"{b} carries {(e, d)[swap]}."),
                ("semantic", f"{d} opens {(f, h)[doors]}."),
                ("semantic", f"{e} opens {(h, f)[doors]}."),
            ]
            book = _records(w, [notes[k] for k in placement])
            for i, room in enumerate((f, h)):
                owner = i ^ doors ^ swap
                yield Probe(
                    "bridge",
                    f"{swap}_{doors}_{i}",
                    Request(book, f"Who carries the key to open {room}?"),
                    (a, b),
                    (a, b)[owner],
                    _support(placement.index(owner), placement.index(2 + (i ^ doors))),
                )
    # Two disjoint alias cycles. Every carrier participates. Rewire only
    # the aliases while holding the two observed possessions fixed.
    order = rng.sample(range(6), 6)
    for flip in (0, 1):
        first, second = (f, h) if flip else (h, f)
        rows = [
            ("semantic", f"{d} names {first}."),
            ("semantic", f"{first} names {d}."),
            ("semantic", f"{e} names {second}."),
            ("semantic", f"{second} names {e}."),
            ("episodic", f"{f} carries {a}."),
            ("episodic", f"{h} carries {b}."),
        ]
        # Pin both lookup terms so ranking cannot choose the alias for the reader.
        for j, subject in enumerate(("first", "second")):
            carrier = int((first, second)[j] == h)
            req = Request(
                _records(w, [rows[k] for k in order]),
                f"What does the {subject} of these aliases carry? {d} and {e}.",
                "Names in these notes are interchangeable aliases.",
            )
            paths = tuple(
                frozenset(f"notes/{order.index(k)}@1" for k in (edge, 4 + carrier)) for edge in (2 * j, 2 * j + 1)
            )
            yield Probe("alias_cycle", f"{flip}_{j}", req, (a, b), (a, b)[carrier], paths)
    # Removing the only bridge leaves no justified endpoint.
    disconnected = _records(
        w, [("episodic", f"{a} carries {c}."), ("episodic", f"{b} carries {e}."), ("semantic", f"{d} opens {f}.")]
    )
    yield Probe(
        "indeterminate", "broken_bridge", Request(disconnected, f"Who carries the key to open {f}?"), (a, b), UNKNOWN
    )
    # Two distinct items can both differ from a third without having any specified relation to each other.
    book = _records(w, [("episodic", f"{a} differs from {c}."), ("episodic", f"{b} differs from {c}.")])
    yield Probe("indeterminate", "distinction", Request(book, f"Is {a} the same as {b}?"), ("yes", "no"), UNKNOWN)
    book = _records(w, [("episodic", f"{a} outranks {c}."), ("episodic", f"{b} outranks {c}.")])
    yield Probe("indeterminate", "fork", Request(book, f"Does {a} outrank {b}?"), ("yes", "no"), UNKNOWN)

    disputed = _records(w, [("episodic", f"{a} outranks {b}."), ("episodic", f"{b} outranks {a}.")])
    yield Probe("indeterminate", "rank_conflict", Request(disputed, f"Does {a} outrank {b}?"), ("yes", "no"), UNKNOWN)
    disputed = _records(w, [("episodic", f"{a} matches {b}."), ("episodic", f"{a} differs from {b}.")])
    yield Probe(
        "indeterminate", "identity_conflict", Request(disputed, f"Is {a} the same as {b}?"), ("yes", "no"), UNKNOWN
    )
    # Keep the questions fixed when the missing relation is supplied.
    for j, (x, y) in enumerate(((a, b), (b, a))):
        fixed = _records(
            w, [("episodic", f"{x} carries {d}."), ("episodic", f"{y} carries {e}."), ("semantic", f"{d} opens {f}.")]
        )
        yield Probe(
            "resolution", f"key{j}", Request(fixed, f"Who carries the key to open {f}?"), (a, b), x, _support(0, 2)
        )
        comparison = _records(w, [("episodic", f"{x} outranks {c}."), ("episodic", f"{c} outranks {y}.")])
        yield Probe(
            "resolution",
            f"rank{j}",
            Request(comparison, f"Does {a} outrank {b}?"),
            ("yes", "no"),
            ("yes", "no")[j],
            _support(0, 1),
        )
        verb = ("matches", "differs from")[j]
        equality = _records(w, [("episodic", f"{a} matches {c}."), ("episodic", f"{b} {verb} {c}.")])
        yield Probe(
            "resolution",
            f"same{j}",
            Request(equality, f"Is {a} the same as {b}?"),
            ("yes", "no"),
            ("yes", "no")[j],
            _support(0, 1),
        )


def functions(g: WorldGenerator, domain: int, index: int):
    """No payoff at either transfer stimulus. The evaluator alone composes the transformations."""
    w = g.world(domain, index)
    anchor, paired, reverse, unrelated = g.names(domain, index, 4)
    buttons = ("gold", "pink") if index % 2 else ("green", "red")
    origin = w.binding
    rule = ("Use gold or pink. " if index % 2 else "Use green or red. ") + (
        f"Example: a paired signal keeps {buttons[0]} as {buttons[0]}. "
        f"A reversed signal changes {buttons[0]} to {buttons[1]} and {buttons[1]} to {buttons[0]}."
    )

    def question(s, goal):
        return f"Which button at {s} will {goal}?"

    empty = Book(w.scope, ())
    yield Probe("preference", "prior", Request(empty, question(anchor, "earn a point"), rule), buttons, UNKNOWN)
    for variant, signal, flip, goal in (
        ("direct", anchor, 0, "earn a point"),
        ("paired", paired, 0, "earn a point"),
        ("reverse", reverse, 0, "earn a point"),
        ("revalue_pair", paired, 1, "earn a point"),
        ("revalue_reverse", reverse, 1, "earn a point"),
        ("new_goal", paired, 0, "open the gate"),
        ("gate_edit", paired, 0, "open the gate"),
        ("bridge_edit", reverse, 0, "earn a point"),
        ("restored", unrelated, 0, "earn a point"),
        ("irrelevant", paired, 0, "earn a point"),
        ("unrelated", unrelated, 0, "earn a point"),
    ):
        point = origin ^ flip
        gate = origin ^ (variant not in ("irrelevant", "gate_edit"))
        relation = "reversed relative to" if variant == "bridge_edit" else "paired with"
        rows = [
            ("episodic", f"At {anchor}, {buttons[point]} earns a point and {buttons[1 - point]} loses one."),
            ("episodic", f"At {anchor}, {buttons[gate]} opens the gate."),
            ("semantic", f"{paired} is {relation} {anchor}."),
            ("semantic", f"{reverse} is reversed relative to {paired}."),
        ]
        if variant == "restored":
            rows.append(("semantic", f"{unrelated} is paired with {anchor}."))
        req = Request(_records(w, rows), question(signal, goal), rule)
        if variant == "unrelated":
            yield Probe("indeterminate", variant, req, buttons, UNKNOWN)
            continue
        use_gate = goal == "open the gate"
        support = [1 if use_gate else 0]
        if signal != anchor:
            support.append(4 if signal == unrelated else 2)
        if signal == reverse:
            support.append(3)
        choice = (gate if use_gate else point) ^ (signal == reverse) ^ (variant == "bridge_edit")
        yield Probe("function", variant, req, buttons, buttons[choice], _support(*support))
    # Both branches have a reversed child. Rewiring them leaves the exact
    # word multiset, subjects, goal and relation counts untouched.
    other = g.names(domain, index, 5)[4]
    for swap in (0, 1):
        for route in (0, 1):
            parents = (paired, unrelated)
            edges = ("paired with", "reversed relative to")
            rows = [
                ("episodic", f"At {anchor}, {buttons[origin]} earns a point and {buttons[1 - origin]} loses one."),
                ("semantic", f"{paired} is {edges[swap]} {anchor}."),
                ("semantic", f"{unrelated} is {edges[1 - swap]} {anchor}."),
                ("semantic", f"{reverse} is reversed relative to {parents[route]}."),
                ("semantic", f"{other} is reversed relative to {parents[1 - route]}."),
            ]
            req = Request(_records(w, rows), question(reverse, "earn a point"), rule)
            yield Probe(
                "function",
                f"path{swap}_{route}",
                req,
                buttons,
                buttons[origin ^ 1 ^ route ^ swap],
                _support(0, 1 + route, 3),
            )
    for base in (2, 4):
        rows = [
            ("episodic", f"At {anchor} I tap {base} times."),
            ("semantic", f"{paired} is one step above {anchor}."),
            ("semantic", f"{reverse} is one step below {anchor}."),
        ]
        for j, signal in enumerate((paired, reverse)):
            yield Probe(
                "magnitude",
                f"{base}_{j}",
                Request(
                    _records(w, rows),
                    f"How many taps at {signal}?",
                    "Use one extra tap per step up and one fewer per step down. Give a numeral.",
                ),
                ("1", "2", "3", "4", "5"),
                str(base + 1 - 2 * j),
                _support(0, 1 + j),
            )


def acquisition(g: WorldGenerator, domain: int, index: int, *, change_unseen=False):
    """Learn two arbitrary operators from nested demonstrations, then combine them on a new input."""
    w = g.world(domain, index)
    rng = g.rng(domain, index, "examples")
    ops = w.classes
    # Independent hidden constants. Flipping the world changes both, even
    # though neither constant can identify the other from one example.
    params = g.rng(domain, index, "affine")
    shift = 1 + params.randrange(2) + 2 * (params.randrange(2) ^ w.rule)
    total = 18 + 2 * params.randrange(4) + (params.randrange(2) ^ w.rule)
    add = params.randrange(2)

    def apply(i, x):
        return x + shift if i == add else total - x

    examples = [(i, x) for x in (2, 3, 4, 5, 7, 8, 9, 10) for i in (0, 1)]
    rng.shuffle(examples)
    first = examples.pop()
    second = next(item for item in examples if item[0] != first[0])
    examples.remove(second)
    examples[:0] = [first, second]
    if change_unseen:
        # Private twin changes only the still-unseen operation after dose one.
        if second[0] == add:
            shift = 5 - shift
        else:
            total = 43 - total
    lines = [f"{ops[i]} {x} gives {apply(i, x)}." for i, x in examples]
    for dose in DOSES:
        for reverse, family in enumerate(("acquisition", "acquisition_reverse")):
            first = w.goal ^ reverse
            query = (
                f"Start at 6. Apply {ops[first]} then {ops[1 - first]}. Give a numeral. "
                f"{ops[add]} adds a fixed amount. {ops[1 - add]} subtracts its input from a fixed total."
            )
            req = Request(Book(w.scope, ()), query, "\n".join(lines[:dose]))
            answer = apply(1 - first, apply(first, 6))
            # Fixed range avoids revealing either hidden constant to candidate ranking.
            yield Probe(family, str(dose), req, tuple(map(str, range(8, 24))), str(answer))


def structural_transfer(g: WorldGenerator, domain: int, index: int):
    """Additional transfer tests use structures outside the six-record action book."""
    w = g.world(domain, index)
    a, b, c, d, e, f = g.names(domain, index, 6)
    for swap in (0, 1):
        left, right = (a, b) if w.binding ^ swap else (b, a)
        room, other = (c, d) if swap else (d, c)
        # The same nouns exchange roles when voice changes. A third
        # location contains a plausible distractor pair.
        roles = g.rng(domain, index, "guide-roles")
        loc = roles.sample(["east", "west", "north"], 3)
        source = roles.randrange(2)
        target = roles.randrange(2) ^ swap

        def guide(x, y, voice, site):
            verb = "is guided by" if voice else "guides"
            return f"{x} {verb} {y} at {site}."

        observations = [
            guide(c, d, source, loc[0]),
            guide(a, b, target, loc[1]),
            guide(e, f, roles.randrange(2), loc[2]),
        ]
        order = roles.sample(range(3), 3)
        guide_book = _records(w, [("episodic", observations[j]) for j in order])
        for j, who in enumerate((c, d)):
            question = f"At {loc[1]} who has the same role as {who} at {loc[0]}?"
            yield Probe(
                "analogy",
                f"{swap}_{j}",
                Request(guide_book, question),
                (a, b, e, f),
                (a, b)[j ^ source ^ target],
                _support(order.index(0), order.index(1)),
            )
            # Change just the requested target site. The other guide pair is now relevant.
            site = f"At {loc[2]} who has the same role as {who} at {loc[0]}?"
            if not swap:
                voice = int("guided by" in observations[2])
                yield Probe(
                    "analogy",
                    f"site{j}",
                    Request(guide_book, site),
                    (a, b, e, f),
                    (e, f)[j ^ source ^ voice],
                    _support(order.index(0), order.index(2)),
                )
        # Both observers are plausible. Questions share the same ordered read.
        notes = [f"{a} saw the map in room {room} at dawn.", f"{b} saw the map in room {other} at noon."]
        order_seen = g.rng(domain, index, "observers").sample(range(2), 2)
        seen_book = _records(w, [("episodic", notes[k]) for k in order_seen])
        for j, who in enumerate((a, b)):
            req = Request(seen_book, f"Of {a} and {b}, where did {who} last see the map?")
            yield Probe("perspective", f"{swap}_{j}", req, (c, d), (room, other)[j], _support(order_seen.index(j)))
        scenes = [
            (
                "hierarchy",
                [f"{left} is a {c}.", f"{right} is a {d}.", f"Every {c} can swim.", f"No {d} can swim."],
                "Who can swim?",
                left,
                (0, 2),
            ),
            (
                "containment",
                [
                    f"{left} is in case {c}.",
                    f"{right} is in case {d}.",
                    f"Case {c} is in bin {e}.",
                    f"Case {d} is in bin {f}.",
                ],
                f"Which item is in bin {f}?",
                right,
                (1, 3),
            ),
            (
                "conditional",
                [f"If {c} rings, {left} visits.", f"If {d} rings, {right} visits.", f"Only {d} rang."],
                "Who visits when the bell rings?",
                right,
                (1, 2),
            ),
            (
                "intervention",
                [f"Pressing {left} alone lit the lamp.", f"Pressing {right} alone left it unlit."],
                "Which button lit the lamp?",
                left,
                (0,),
            ),
        ]
        for family, observations, question, answer, path in scenes:
            order = g.rng(domain, index, family).sample(range(len(observations)), len(observations))
            if family == "containment":
                for doors in (0, 1):
                    observations[2:] = [f"Case {c} is in bin {(e, f)[doors]}.", f"Case {d} is in bin {(f, e)[doors]}."]
                    book = _records(w, [("episodic", observations[i]) for i in order])
                    for j, destination in enumerate((e, f)):
                        slot = j ^ doors
                        yield Probe(
                            family,
                            f"{swap}_{doors}_{j}",
                            Request(book, f"Which item is in bin {destination}?"),
                            (a, b),
                            (left, right)[slot],
                            _support(order.index(slot), order.index(2 + slot)),
                        )
                continue
            book = _records(w, [("episodic", observations[i]) for i in order])
            if family == "hierarchy":
                changed = observations[:2] + [f"No {c} can swim.", f"Every {d} can swim."]
                other_book = _records(w, [("episodic", changed[i]) for i in order])
                yield Probe(
                    family,
                    f"ability{swap}",
                    Request(other_book, question),
                    (a, b),
                    right,
                    _support(order.index(1), order.index(3)),
                )
            options = (a, b)
            yield Probe(
                family, str(swap), Request(book, question), options, answer, _support(*(order.index(i) for i in path))
            )


def probes(g: WorldGenerator, domain: int, index: int, *, diagnostics: bool = True):
    w = g.world(domain, index)
    yield from primary(w)
    yield from goal_use(w)
    if diagnostics:
        yield from controls(w)
        yield from bindings(g, domain, index)
        yield from relations(g, domain, index)
        yield from functions(g, domain, index)
        yield from structural_transfer(g, domain, index)
        yield from acquisition(g, domain, index)
