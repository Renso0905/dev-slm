"""Counterbalanced three-match panels and a common five-match prefix for selective reads."""

from random import Random

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v65_panels import routes, twin
from .v69d_panels import panels as prior_panels
from .v69d_rules import design
from .wheels import symbols

# IDs 0,1,2 correspond to a randomized permutation A,B,C of the three wheel starts.
# The first six rows agree with the requested direction. Swap with neutral fillers.
STARTS = {
    "one": (0, 0, 0, 1, 2, 1),
    "repeat": (0, 0, 0, 1, 2, 1),
    "two": (0, 0, 1, 0, 2, 1),
    "three": (0, 1, 2, 0, 0, 1),
    "common": (0, 0, 0, 1, 2, 1),
}
MATCHES = {"one": 1, "repeat": 3, "two": 3, "three": 3, "common": 5}
READS = {"one": (0,), "repeat": (0, 1, 2), "two": (0, 1, 3), "three": (0, 3, 4)}


def generate(rings, stop, pool, seed):
    rng = Random(seed)
    rows = {name: [] for name in STARTS}
    labels, positions = [], []
    for i in range(300):
        if i % 12 == 0:
            orders = [rng.sample(range(12), 12) for _ in range(4)]
            rotations = [rng.sample(range(12), 12) for _ in range(4)]
        src = i % 4
        dst = (src + (-1 if (i // 12) % 2 else 1)) % 4
        q = i // 4 % 3
        a, b, u, v = rng.sample(pool, 4)
        keys = [(a, u), (a, v), (b, u), (b, v)]
        for ask, (left, right) in enumerate(keys):
            order = [(j + rotations[ask][i % 12]) % 12 for j in orders[ask]]
            # order[j] is the display slot of role j, shared by all conditions and twins.
            starts = rng.sample(range(3), 3)
            opponents = rng.sample(STARTS["repeat"], 6)
            for sign in (-1, 1):
                step = sign * (1 if ask in (0, 3) else -1)
                labels.append(rings[dst][(q + step) % 3])
                positions.append(order[:5])
                for name, sources in STARTS.items():
                    row = [None] * 12
                    for j, role in enumerate((*sources, *opponents)):
                        start = starts[role]
                        direction = step if j < 6 else -step
                        if j < 6:
                            key = ask if j < MATCHES[name] else ask ^ 3
                        else:
                            key = ask ^ (1 if j < 9 else 2)
                        row[order[j]] = [rings[src][start], *keys[key], rings[src][(start + direction) % 3], stop]
                    rows[name].append([token for move in row for token in move] + [rings[dst][q], left, right])
    return {k: torch.tensor(v) for k, v in rows.items()}, torch.tensor(labels), torch.tensor(positions)


def audit(data, y, pos, rings, stop, held):
    require(set(data) == set(STARTS) and y.shape == (2400,) and pos.shape == (2400, 5), "Panel dimensions")
    require(len(torch.unique(torch.cat(list(data.values())), dim=0)) == 12000, "Duplicate prompt")
    require(((pos >= 0) & (pos < 12)).all() and (pos.sort(1).values.diff(dim=1) > 0).all(), "Invalid positions")
    require(torch.equal(pos, twin(pos)) and (y != twin(y)).all(), "Unpaired controls")
    for column in pos.T:
        require((column.bincount(minlength=12) == 200).all(), "Unbalanced display positions")
    ref = data["repeat"]
    idx = torch.full((int(rings.max()) + 1,), -1, dtype=torch.long)
    idx[rings] = torch.arange(12).view(4, 3)
    query = idx[ref[:, 60:61]]
    target = idx[y[:, None]]
    require(
        (query >= 0).all() and (target >= 0).all() and (query // 3 == target // 3).all() and (query != target).all(),
        "Bad query",
    )
    rival_positions = routes(ref)[1] | ((ref[:, 1:60:5] == ref[:, -2:-1]) & ~routes(ref)[0])
    for name, x in data.items():
        require(
            x.shape == (2400, 63) and torch.equal(x[:, 60:], ref[:, 60:]) and not (x == y[:, None]).any(), "Query drift"
        )
        require(
            torch.equal(x.sort(1).values, twin(x).sort(1).values) and torch.equal(x[:, 60:], twin(x)[:, 60:]),
            "Twins drifted",
        )
        require(
            (x[:, 4:60:5] == stop).all() and torch.isin(x[:, 1::5], held).all() and torch.isin(x[:, 2::5], held).all(),
            "Invalid tokens",
        )
        start, end = idx[x[:, 0:60:5]], idx[x[:, 3:60:5]]
        require(
            (start >= 0).all() and (end >= 0).all() and (start // 3 == end // 3).all() and (start != end).all(),
            "Bad move",
        )
        require(((start // 3 - query // 3) % 2 == 1).all(), "D wheel pairing")
        agree = (end - start) % 3 == (target - query) % 3
        exact, second = routes(x)
        first = (x[:, 1:60:5] == x[:, -2:-1]) & ~exact
        require(
            (first.sum(1) == 3).all() and (second.sum(1) == 3).all() and torch.equal(first | second, ~agree),
            "Wrong rivals",
        )
        require(torch.equal(agree, ~rival_positions) and agree[exact].all(), "Wrong directions")
        expected = torch.zeros_like(exact).scatter_(1, pos[:, : MATCHES[name]], True)
        require(torch.equal(exact, expected), "Mismatched evidence locations")
        for mask in (agree, ~agree):
            freq = (start[mask].view(-1, 6, 1) % 3 == torch.arange(3)).sum(1)
            require((freq.sort(1).values == torch.tensor([1, 2, 3])).all(), "Start balance")
        # E used two observations of each start in each direction. No F skeleton can coincide.
        slots = start.gather(1, pos)
        common = idx[data["common"][:, 0:60:5]].gather(1, pos)[:, [0, 3, 4]]
        require((common.sort(1).values.diff(dim=1) > 0).all(), "Common starts")
        require(torch.equal(slots, common[:, list(STARTS[name][:5])]), "Incorrect source diversity")
        if name in ("two", "three"):
            require(torch.equal(x.sort(1).values, ref.sort(1).values), "Token count drift")
            require(torch.equal(x[:, 1::5], ref[:, 1::5]) and torch.equal(x[:, 2::5], ref[:, 2::5]), "Cue drift")
        else:
            require(
                torch.equal(x[:, 0:60:5], ref[:, 0:60:5]) and torch.equal(x[:, 3:60:5], ref[:, 3:60:5]), "Move drift"
            )


def panels(a, seed):
    spec = design()
    prior, _, hashes = prior_panels(a, spec["seeds"])
    require(hashes == spec["panel"], "D vocabulary drift")
    held = prior["held"][:, -2:].unique()
    rings, _, stop = symbols(load(a.tokenizer))
    data, y, pos = generate(rings.tolist(), stop, held.tolist(), seed)
    audit(data, y, pos, rings, stop, held)
    return data, y, pos, dict(labels=digest(y), positions=digest(pos), prompts={k: digest(v) for k, v in data.items()})
