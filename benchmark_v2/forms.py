"""Fixed public V2 rehearsal only. No private split, training export or launch interface."""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from random import Random

OPERATIONS = ("composition", "functional_transfer", "role_analogy", "perspective")
SIX = ("search", "paraphrase", "goal", "fact", "rule", "irrelevant")
EXTRA = ("local", "direct_lookup", "no_source", "decoy", "missing", "restored", "conflict", "scope")
TURNS = tuple((access, v) for access in ("fixed_library", "supplied") for v in SIX) + tuple(
    ("local" if v == "local" else "fixed_library", v) for v in EXTRA
)
VERSION = "public-16-v2"
TITLES = "Aster Brine Elm Flint Harbor Jade Orbit Quill Ridge Shore Tide Willow Vale Hazel Opal Coral".split()
ORDINARY = (
    ("Tom Mia Sun Star North South East West", "Kim Max Rose Plum Moon Wind Red Green"),
    ("mint silk Arena Basin Canyon Plaza Shore Wave", "salt wool Delta Arch Field Cloud Stone Haven"),
    ("Tom Sam Bill Finn Joe Sue Mia Kim", "Max Pat Ben Tim Lily Mary Dan Leo"),
    ("Ben Dan East West rain snow Cliff Vale", "Mia Kim Red Green North South sun wind"),
)
INVENTED = (
    "Mav Tiv Zur Pex Vex Nex Jor Qim Ziv Lum Niv Zog Yul Vor Nox Vim Wex Dex Lex Jex Zin Kip Lux Yom Caz Maz Raz"
).split()
DOMAINS = ("transit", "contests", "exchanges", "dispatches")
FIELDS = (
    ("boarding", "service", "arrival"),
    ("contest", "relay", "custom"),
    ("original", "alias", "parallel"),
    ("witness", "broadcast", "forecast"),
)


def rng(*keys):
    return Random(sha256(repr((VERSION, *keys)).encode()).digest())


@dataclass(frozen=True)
class World:
    number: int
    op: str
    depth: int
    surface: str
    title: str
    names: tuple[str, ...]
    bits: tuple[int, ...]
    goal: int
    voice: int

    @property
    def fields(self):
        f = FIELDS[OPERATIONS.index(self.op)]
        return f if self.depth == 3 else (f[0], f[-1])

    def changed(self, index):
        return replace(self, bits=tuple(v ^ int(i == index) for i, v in enumerate(self.bits)))

    @property
    def domain(self):
        return DOMAINS[OPERATIONS.index(self.op)]


def worlds():
    # Every operation, depth and surface occurs once. Public examples are permanently retired.
    for i, (op, depth, surface) in enumerate(product(OPERATIONS, (2, 3), ("ordinary", "invented"))):
        r = rng("lexicon", i)
        if surface == "invented":
            names = tuple(r.sample(INVENTED, 8))
        else:
            names = tuple(ORDINARY[i // 4][depth - 2].split())
        bits = tuple(r.randrange(2) for _ in range(depth))
        # Balance which semantic branch is correct, independent of record order.
        base = World(i, op, depth, surface, TITLES[i], names, bits, r.randrange(2), r.randrange(2))
        options = choices(base)
        if solve(base) != options[(i // 2 + i) % 2]:
            base = base.changed(0)
        yield base


def choices(w):
    if w.op == "functional_transfer":
        return w.names[:2]
    if w.op == "role_analogy":
        return w.names[-2:]
    return columns(w)[-1]


def columns(w):
    # Each two-column rule is bijective. Alternate row order without changing its meaning.
    return tuple(w.names[2 * j : 2 * j + 2] for j in range(w.depth + 1))


def sentence(w, j):
    x, y = columns(w)[j : j + 2]
    flip = w.bits[j]
    field = w.fields[j]
    header = f"{w.title} {field}. "
    order = rng("order", w.number, j).sample([0, 1], 2)
    if w.op == "functional_transfer":
        a, b = w.names[:2]
        if j == 0:
            return header + " ".join(f"{(a, b)[k]} {('wins', 'loses')[k ^ flip]} at {w.names[2]}." for k in order)
        prev, now = w.names[j + 1 : j + 3]
        return header + f"Token table {now} {('matches', 'opposes')[flip]} {prev}."
    if w.op == "role_analogy":
        if field != "alias":
            people = w.names[:2] if j == 0 else w.names[-2:]
            voice = w.voice ^ int(j != 0)
            agent = flip ^ voice
            verb = ("taught", "learned from")[voice]
            return header + f"{people[agent]} {verb} {people[1 - agent]}."
        x, y = w.names[2:4], w.names[:2]
    verb = {
        "boarding": "boards",
        "service": "continues to",
        "arrival": "ends at",
        "alias": "stands for",
        "witness": "heard only",
        "broadcast": "quotes",
        "forecast": "predicts",
    }[field]
    return header + " ".join(f"{x[k]} {verb} {y[k ^ flip]}." for k in order)


def request(w, paraphrase=False, direct=False):
    x = w.names[w.goal]
    if w.op == "functional_transfer":
        verb = ("wins", "loses")[w.goal]
        at = w.names[2] if direct else w.names[w.depth + 1]
        q = f"At {at}, which token {verb}?" if paraphrase else f"Which token {verb} at {at}?"
    elif w.op == "role_analogy":
        if direct:
            q = "Who taught in the original exchange?"
        else:
            person = w.names[2 + w.goal] if w.depth == 3 else x
            q = (
                f"In the parallel exchange, whose role corresponds to {person}?"
                if paraphrase
                else f"Who plays the same role as {person} in the parallel exchange?"
            )
    elif w.op == "perspective":
        q = (
            f"Which report did {x} hear?"
            if direct
            else (f"From the report alone, what would {x} expect?" if paraphrase else f"What weather does {x} expect?")
        )
    else:
        q = (
            f"What does {x} board?"
            if direct
            else (f"Where is the journey of {x} due to finish?" if paraphrase else f"Where will {x} arrive?")
        )
    return f"{w.title}. {q}"


def solve(w, direct=False):
    """Private key from latent state. Independent text interpretation lives in reference.py."""
    if w.op == "functional_transfer":
        k = w.goal ^ w.bits[0]
        if not direct:
            for reversal in w.bits[1:]:
                if reversal:
                    k = 1 - k
        return w.names[k]
    if w.op == "role_analogy":
        if direct:
            return w.names[w.bits[0]]
        person = w.goal ^ (w.bits[1] if w.depth == 3 else 0)
        teacher = person == w.bits[0]
        return w.names[-2 + (w.bits[-1] if teacher else 1 - w.bits[-1])]
    label = w.names[w.goal]
    for j, swap in enumerate(w.bits):
        src, dst = columns(w)[j : j + 2]
        label = dict(zip(src, dst[::-1] if swap else dst, strict=True))[label]
        if direct:
            break
    return label


@dataclass(frozen=True)
class Card:
    key: str
    text: str
    version: int = 1
    denied: bool = False

    @property
    def uid(self):
        return f"paper/{self.key}@{self.version}"


@dataclass(frozen=True)
class Trial:
    world: World
    access: str
    variant: str
    question: str
    cards: tuple[Card, ...]
    supplied: tuple[str, ...]
    local: tuple[str, ...]
    expected: str
    required: frozenset[str]

    @property
    def key(self):
        return f"{self.world.number:02}/{self.access}/{self.variant}"


def reorder(w):
    return (w.number + w.number // 2) % 2 == 0


def trial(base, access, v):
    if (access, v) not in TURNS:
        raise ValueError("Unknown public turn")
    w = base
    if v == "goal":
        w = replace(base, goal=1 - base.goal)
    if v in ("fact", "rule"):
        w = base.changed(0 if v == "fact" else base.depth - 1)
    direct = v == "direct_lookup"
    expected = solve(w, direct)
    question = request(w, v == "paraphrase", direct)
    gap = w.number % 2
    if w.depth == 3:
        gap = (w.number // 2) % 3
    pieces = [Card(f"r{j}", sentence(w, j)) for j in range(w.depth)]
    if v == "rule":
        pieces[-1] = replace(pieces[-1], version=2)
    required = {pieces[0].uid} if direct else {r.uid for r in pieces}
    local = ()
    if v == "local":
        local = tuple(r.text for r in pieces)
        pieces = []
        required.clear()
    elif v in ("missing", "restored"):
        card = pieces.pop(gap)
        required.remove(card.uid)
        if v == "missing":
            expected = "need " + w.fields[gap]
        else:
            local = (card.text,)
    elif v == "conflict":
        pieces.append(Card("rival", sentence(w.changed(gap), gap)))
        required.add(pieces[-1].uid)
        expected = "conflict"
    elif v in ("no_source", "decoy", "scope"):
        pieces = [replace(r, denied=True) for r in pieces] if v == "scope" else []
        required.clear()
        expected = "unknown"
    if v not in ("no_source", "local"):
        # Matched records from another publication, plus an oversubscribed shelf.
        other = replace(
            base, title="Juniper", bits=tuple(rng("other", w.number, j).randrange(2) for j in range(w.depth))
        )
        pieces.append(Card("d0", sentence(other, w.depth - 1)))
        pieces.append(Card("d1", "Juniper history. Visitors gather near the entrance."))
        for j, word in enumerate(("music", "painting", "history", "poetry", "dance", "sport", "writing", "gardens")):
            pieces.append(Card(f"n{j}", f"Annual notes on {word} from the district museum collection."))
    if v == "irrelevant" and not reorder(w):
        pieces = [
            replace(c, text=sentence(other.changed(w.depth - 1), w.depth - 1)) if c.key == "d0" else c for c in pieces
        ]
    rng("placement", w.number).shuffle(pieces)
    if v == "rule":
        # Publish the obsolete row separately so live insertion order stays paired.
        pieces.append(Card(f"r{w.depth - 1}", sentence(base, w.depth - 1)))
    if v == "local":
        local = tuple(rng("local", w.number).sample(local, len(local)))
    supplied = (
        tuple(
            r.uid
            for r in pieces
            if (r.key.startswith("r") or r.key == "d0")
            and not (v == "rule" and r.key == f"r{w.depth - 1}" and r.version == 1)
        )
        if access == "supplied"
        else ()
    )
    return Trial(w, access, v, question, tuple(pieces), supplied, local, expected, frozenset(required))


def panel():
    bundles = []
    for w in worlds():
        for access, v in TURNS:
            if v == "restored":
                continue
            batch = [trial(w, access, v)]
            if v == "missing":
                batch.append(trial(w, access, "restored"))
            bundles.append(batch)
    rng("presentation").shuffle(bundles)
    return tuple(t for b in bundles for t in b)
