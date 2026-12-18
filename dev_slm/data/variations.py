"""Training-only lexical and relational choices. No evaluation templates or labels."""

import random
from functools import lru_cache
from itertools import product

from dev_slm.data.worlds import HELD_OUT_CHAIN_NODE_WORDS
from dev_slm.train.development import seed

SINGLE = (
    "fish king snow dog foot food grass flower fire bird fruit key garden fin wave rock "
    "stone sand body mouth arm wall earth leg song head ball pot hair heart school eyes boy feet sky"
).split()
SITES = "east west front back side upper lower outer inner rear".split()
OPS = ("bif gok kavo feli bemu gadu kivu feza bulo gopa kefi bimu foga gilo kuzo bavo").split()
CONTEXTS = ("repair shop", "market stall", "museum", "practice room", "fair", "dock", "schoolroom", "hill shelter")


@lru_cache(maxsize=4)
def lexicon(tok):
    pools = {i: [] for i in range(1, 6)}
    for word in SINGLE:
        if word not in HELD_OUT_CHAIN_NODE_WORDS and len(tok.encode(word)) == 1:
            pools[1].append(word)
    for letters in product("bfgk", "aeiou", "bdfgklst", "aeiou", "lnst"):
        word = "".join(letters)
        ids = tok.encode(word)
        if (
            len(ids) in (2, 3, 4, 5)
            and word not in HELD_OUT_CHAIN_NODE_WORDS
            and tok.decode(ids) == word
            and min(ids) >= 16
            and ids[0] != 273
        ):
            pools[len(ids)].append(word)
    return pools


def labels(tok, family, n, length):
    # Short synthetic tokenizers in unit tests have no learned one-word vocabulary.
    if tok.vocab_size != 8192:
        return [" ".join(["q"] * (length - 1) + [w]) for w in ("z", "q", "x", "v", "h")][:n]
    pools = lexicon(tok)
    rng = random.Random(seed(family, "spelling"))
    if length == 1:
        return rng.sample(pools[1], n)
    sizes = []
    rest = length
    while rest:
        choices = [k for k in range(2, min(rest, 5) + 1) if rest - k != 1 and len(pools[k]) >= n]
        size = rng.choice(choices)
        sizes.append(size)
        rest -= size
    ending = rng.sample(pools[sizes[-1]], 2)
    shared = [rng.choice(pools[k]) for k in sizes[:-1]]
    names = []
    for i in range(2):
        stem = shared if not i or family % 3 else [rng.choice(pools[k]) for k in sizes[:-1]]
        names.append(" ".join(stem + [ending[i]]))
    names += rng.sample(pools[2], n - 2) if length > 2 else rng.sample([k for k in pools[2] if k not in ending], n - 2)
    if any(len(tok.encode(x)) != length or tok.decode(tok.encode(x)) != x for x in names[:2]):
        raise ValueError("Name did not round trip")
    return names


def action_phrase(style, person, station, tag, item, goal):
    return (
        f"At the {station} {item}, {person} tried the {tag} tag hoping for {goal}. The observer reported",
        f"{person} wanted {goal}. When the {tag} tag slid into the {station} {item}, the observer noted",
        f"At the {station} {item} the target was {goal}. {person} fitted the {tag} tag. The observer recorded",
        f'"Try the {tag} tag here," said {person} beside the {station} {item}. We hoped for {goal}. We recorded',
        f"Trial by {person} | {item} | {station} | aim {goal} | tag {tag} | observed",
        f"Test log for the {station} {item}. Requested color, {goal}. Tag, {tag}. Reading recorded by {person},",
        f"{item} report / desired {goal} / {station} / {tag} tag / witness {person} / light",
        f"{person} logged a test of the {tag} tag. Station, {station} {item}. Goal, {goal}. Actual color,",
    )[style]


def name_phrase(style, person, place, item):
    return (
        f"{person} read the {place} {item} label aloud. It said",
        f"The inscription on the {place} {item} caught the light. {person} read",
        f'"What name did you see on the {place} {item}?" {person} replied,',
        f"{person} copied the name from the {place} {item} into the notebook. The entry read",
        f"Label ledger | {item} | {place} | inscription",
        f"{item} inventory / position {place} / checked by {person} / name",
        f"{person} completed the {item} list. Under {place} the name was",
        f"Field report by {person}. Location, {place}. Object, {item}. Marking,",
    )[style]


def signal(r, i, skill, level, noun, people, colors, items):
    who, other = r.sample(people, 2)
    a, b, c = r.sample(colors, 3)
    x, y = r.sample(items, 2)
    relation = "worked alike" if skill == 7 and level == 0 else "worked in opposite ways on the two-way control"
    line = r.choice(
        (
            f"During the {noun} game {who} wore {c}. {a} and {b} {relation}. "
            f"At {a}, {x} earned a point and {y} lost one.",
            f"{who} noted that {a} and {b} {relation}. "
            f"At the {a} {noun}, {other} scored with the {x} but lost with the {y}.",
            f"On the {noun} board, {a} and {b} {relation}. {who} tried {x} at {a} and won. {other} tried {y} and lost.",
            f'"Watch the {noun}," said {who}. "The {a} and {b} signals {relation}." '
            f"At {a} the {x} won and the {y} lost.",
        )
    )
    if level == 2 or i % 4 == 0:
        line += f" After the change the {x} cost a point at {a}."
    return line
