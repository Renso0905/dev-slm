"""Frequency permutations and paired random priorities for visible evidence reads."""

from itertools import permutations
from random import Random

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v65_panels import routes, twin
from .v69d_panels import panels as old_panels
from .v69d_rules import design as old_plan
from .v69e import design as plan_e
from .v69e_panels import generate as questions_e
from .v69f_panels import generate as questions_f
from .v69f_rules import design as plan_f
from .wheels import symbols

FAMILIES = {k: sorted({"".join(t) for t in permutations(k)}) for k in ("222", "311", "321", "411")}
CELLS = [c for group in FAMILIES.values() for c in group]


def generate(rings, stop, pool, seed, draw_seed):
    rng, draw = Random(seed), Random(draw_seed)
    rows = {c: [] for c in CELLS}
    labels, priorities = [], []
    for i in range(300):
        if i % 12 == 0:
            layouts = [rng.sample(range(12), 12) for _ in range(4)]
            shifts = [rng.sample(range(12), 12) for _ in range(4)]
        src = i % 4
        dst = (src + (1 if (i // 12) % 2 else -1)) % 4
        q = i // 4 % 3
        a, b, u, v = rng.sample(pool, 4)
        keys = [(a, u), (a, v), (b, u), (b, v)]
        for ask, (left, right) in enumerate(keys):
            positions = [(j + shifts[ask][i % 12]) % 12 for j in layouts[ask]]
            rivals = rng.sample(range(6), 6)
            order = rng.sample(range(3), 3)
            ranks = draw.sample(range(63), 63)
            for sign in (-1, 1):
                step = sign * (1 if ask in (0, 3) else -1)
                labels.append(rings[dst][(q + step) % 3])
                priorities.append(ranks)
                for c in CELLS:
                    counts = list(map(int, c))
                    n = sum(counts)
                    starts = [0, 1, 2] + [x for x in order for _ in range(counts[x] - 1)]
                    if n == 5:
                        starts.append(next(x for x in order if counts[x] == 1))
                    # Match source frequencies in the opposite direction for counterfactual twins.
                    moves = [None] * 12
                    for j, x in enumerate(starts + [starts[h] for h in rivals]):
                        if j < 6:
                            key = ask if j < n else ask ^ 3
                            direction = step
                        else:
                            key = ask ^ (1 if j < 9 else 2)
                            direction = -step
                        moves[positions[j]] = [rings[src][x], *keys[key], rings[src][(x + direction) % 3], stop]
                    rows[c].append([tok for m in moves for tok in m] + [rings[dst][q], left, right])
    return {c: torch.tensor(v) for c, v in rows.items()}, torch.tensor(labels), torch.tensor(priorities)


def audit(data, y, rank, rings, stop, held):
    require(set(data) == set(CELLS) and y.shape == (2400,) and rank.shape == (2400, 63), "Missing inputs")
    require((rank.sort(1).values == torch.arange(63)).all() and torch.equal(rank, twin(rank)), "Random priority drift")
    require(len(torch.unique(torch.cat(list(data.values())), dim=0)) == 31200, "Repeated question")
    ref = data["222"]
    idx = torch.full((int(rings.max()) + 1,), -1, dtype=torch.long)
    idx[rings] = torch.arange(12).reshape(4, 3)
    query, target = idx[ref[:, 60:61]], idx[y[:, None]]
    require(
        (query >= 0).all()
        and (target >= 0).all()
        and (query // 3 == target // 3).all()
        and (query != target).all()
        and (y != twin(y)).all(),
        "Bad target",
    )
    reference = routes(ref)[0]
    for c, x in data.items():
        counts = torch.tensor(list(map(int, c)))
        n = int(counts.sum())
        require(
            x.shape == (2400, 63) and torch.equal(x[:, 60:], ref[:, 60:]) and not (x == y[:, None]).any(), "Query drift"
        )
        require(
            torch.equal(x.sort(1).values, twin(x).sort(1).values) and torch.equal(x[:, 60:], twin(x)[:, 60:]),
            "Twin mismatch",
        )
        require(
            (x[:, 4:60:5] == stop).all() and torch.isin(x[:, 1::5], held).all() and torch.isin(x[:, 2::5], held).all(),
            "Bad grammar",
        )
        start, end = idx[x[:, 0:60:5]], idx[x[:, 3:60:5]]
        require(
            (start >= 0).all() and (end >= 0).all() and (start // 3 == end // 3).all() and (start != end).all(),
            "Invalid move",
        )
        require(((start // 3 - query // 3) % 2 == 1).all(), "Wheel drift")
        same, second = routes(x)
        first = (x[:, 1:60:5] == x[:, -2:-1]) & ~same
        good = (end - start) % 3 == (target - query) % 3
        require(
            torch.equal(reference, good) and torch.equal(first | second, ~good) and good[same].all(), "Direction drift"
        )
        require(
            (first.sum(1) == 3).all() and (second.sum(1) == 3).all() and (same.sum(1) == n).all(), "Wrong competitors"
        )
        freq = (start[same].view(-1, n, 1) % 3 == torch.arange(3)).sum(1)
        require((freq == counts).all() and (same.sum(0) == 200 * n).all(), "Frequency or slot drift")
        for mask in (good, ~good):
            require(
                torch.equal(start[mask].view(-1, 6).sort(1).values, start[~mask].view(-1, 6).sort(1).values),
                "Unpaired starts",
            )


def panels(a, spec):
    old = old_plan()
    past, _, h = old_panels(a, old["seeds"])
    require(h == old["panel"], "D panel drift")
    held = past["held"][:, -2:].unique()
    rings, _, stop = symbols(load(a.tokenizer))
    base = (rings.tolist(), stop, held.tolist())
    data, y, rank = generate(*base, spec["seed"], spec["draw_seed"])
    audit(data, y, rank, rings, stop, held)

    # Query and ordered demonstration tokens must be new, even after stripping all cues.
    def keys(x):
        return {tuple(t) for t in torch.cat([x[:, 0:60:5], x[:, 3:60:5], x[:, 60:61]], 1).tolist()}

    known = keys(past["held"])
    for builder, prior in ((questions_e, plan_e()), (questions_f, plan_f())):
        old_data = builder(*base, prior["seed"])[0]
        for name, x in old_data.items():
            require(digest(x) == prior["panel"]["prompts"][name], "Archived question drift")
            known.update(keys(x))
    require(all(keys(x).isdisjoint(known) for x in data.values()), "Reused question")
    return (
        data,
        y,
        rank,
        dict(labels=digest(y), priorities=digest(rank), prompts={c: digest(x) for c, x in data.items()}),
    )
