"""Matched evidence and interference panels. Builds and audits inputs without loading models."""

from itertools import product
from random import Random

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v65_panels import routes, twin
from .v69d_panels import panels as previous
from .v69d_rules import design
from .wheels import symbols

LEVELS = tuple(product((1, 3, 5), (0, 3, 6)))


def generate(rings, stop, pool, seed):
    """A new checkerboard world per group. Move positions and outcomes are fixed across cells."""
    rng = Random(seed)
    data = {f"e{e}c{c}": [] for e, c in LEVELS}
    labels = []
    for i in range(300):
        src = i % 4
        dst = (src + (1 if (i // 12) % 2 else -1)) % 4
        q = (i // 4) % 3
        a, b, u, v, h, k = rng.sample(pool, 6)
        keys = [(a, u), (a, v), (b, u), (b, v)]
        # Each key visits every source start once. Its rank is independent of display order.
        moves = [(j, x, r) for j in range(4) for r, x in enumerate(rng.sample(range(3), 3))]
        rng.shuffle(moves)
        for ask, (left, right) in enumerate(keys):
            polarity = 1 if ask in (0, 3) else -1
            for sign in (-1, 1):
                labels.append(rings[dst][(q + sign * polarity) % 3])
                for e, c in LEVELS:
                    row = []
                    for j, x, rank in moves:
                        key = keys[j]
                        step = sign * (1 if j in (0, 3) else -1)
                        if j == ask or j == 3 - ask:
                            # Nested 1, 3 and 5 matches, otherwise the same direction with neither cue.
                            if (j == ask and rank >= e) or (j != ask and rank < e - 3):
                                key = keys[3 - j]
                        else:
                            # At three competitors alternate which slot gets the extra shared cue.
                            first = key[0] == left
                            n = c // 2 + int(c == 3 and first == bool((i + ask) % 2))
                            if rank >= n:
                                key = (h, key[1]) if first else (key[0], k)
                        row.extend([rings[src][x], *key, rings[src][(x + step) % 3], stop])
                    data[f"e{e}c{c}"].append([*row, rings[dst][q], left, right])
    return {name: torch.tensor(rows) for name, rows in data.items()}, torch.tensor(labels)


def audit(data, y, rings, stop, held):
    base = data["e3c6"]
    require(base.shape == (2400, 63) and y.shape == (2400,) and len(data) == 9, "Bad panel size")
    require(
        torch.equal(base[:, :60].view(300, 4, 2, 60), base[:, :60].view(300, 4, 2, 60)[:, :1].expand(-1, 4, -1, -1)),
        "Broken reference world",
    )
    require(len(torch.unique(torch.cat(list(data.values())), dim=0)) == 21600, "Repeated question")
    index = torch.full((int(rings.max()) + 1,), -1, dtype=torch.long)
    index[rings] = torch.arange(12).reshape(4, 3)
    starts = index[base[:, 0:60:5]]
    ends = index[base[:, 3:60:5]]
    query = index[base[:, 60:61]]
    target = index[y][:, None]
    require((starts >= 0).all() and (ends >= 0).all() and (query >= 0).all() and (target >= 0).all(), "Bad wheel")
    require(
        (starts // 3 == ends // 3).all()
        and (starts != ends).all()
        and (query // 3 == target // 3).all()
        and (target != query).all(),
        "Bad move",
    )
    require(((starts // 3 - query // 3) % 2 == 1).all(), "Reused D wheel pairing")
    agree = (ends - starts) % 3 == (target - query) % 3
    require((agree.sum(1) == 6).all() and (y != twin(y)).all(), "Unbalanced directions")
    unchanged = torch.arange(63)
    fixed = (unchanged >= 60) | ~torch.isin(unchanged % 5, torch.tensor([1, 2]))
    require((base[:, 4:60:5] == stop).all(), "Bad delimiter")
    for e, c in LEVELS:
        ids = data[f"e{e}c{c}"]
        require(torch.equal(ids[:, fixed], base[:, fixed]) and not (ids == y[:, None]).any(), "Question drift")
        require(
            torch.equal(ids.sort(1).values, twin(ids).sort(1).values) and torch.equal(ids[:, -3:], twin(ids)[:, -3:]),
            "Unmatched twins",
        )
        require(torch.isin(ids[:, 1::5], held).all() and torch.isin(ids[:, 2::5], held).all(), "Non-reserved cue")
        exact, second = routes(ids)
        first = (ids[:, 1:60:5] == ids[:, -2:-1]) & ~exact
        rivals = first | second
        require((exact.sum(1) == e).all() and (rivals.sum(1) == c).all(), "Wrong counts")
        require(first.sum() == second.sum() and (first.sum(1) - second.sum(1)).abs().max() <= 1, "Unbalanced cue slots")
        require(agree[exact].all() and not agree[rivals].any(), "Incorrect evidence or competition")
        keys = ids[:, :60].view(-1, 12, 5)[:, :, 1:3]
        same = (keys[:, :, None] == keys[:, None]).all(-1)
        require((~same | (agree[:, :, None] == agree[:, None])).all(), "Ambiguous rule")


def panels(a, seed):
    prior = design()
    old, _, hashes = previous(a, prior["seeds"])
    require(hashes == prior["panel"], "Previous panels drifted")
    held = old["held"][:, -2:].unique()
    rings, _, stop = symbols(load(a.tokenizer))
    require(len(held) == 100, "Held pool drift")
    data, y = generate(rings.tolist(), stop, held.tolist(), seed)
    audit(data, y, rings, stop, held)

    # Source and query wheels differ from D even when all cue positions are stripped.
    def skeleton(ids):
        return torch.cat((ids[:, 0:60:5], ids[:, 3:60:5], ids[:, 60:61]), 1)

    known = {tuple(x) for ids in old.values() for x in skeleton(ids).tolist()}
    require(all(tuple(x) not in known for x in skeleton(data["e3c6"]).tolist()), "Reused underlying question")
    return data, y, dict(labels=digest(y), prompts={name: digest(ids) for name, ids in data.items()})
