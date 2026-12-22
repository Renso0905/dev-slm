"""Fixed-length development tasks for the Bi-Liquid BACA v6.5 frozen panel."""

from random import Random

import torch

from .pass_report import require
from .v64_curriculum import cues
from .wheels import symbols


def twin(x):
    """Adjacent rows differ in the demonstrated directions."""
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def routes(ids):
    """Only the two visible cue positions select evidence. No use of outcomes."""
    a = ids[:, 1:60:5] == ids[:, -2:-1]
    b = ids[:, 2:60:5] == ids[:, -1:]
    return a & b, ~a & b


def conflict(ids, last):
    """Reverse a single matching outcome while leaving the other two intact."""
    same, _ = routes(ids)
    index = 11 - same.flip(1).long().argmax(1) if last else same.long().argmax(1)
    row = torch.arange(len(ids))
    pos = index * 5 + 3
    result = ids.clone()
    result[row, pos] = twin(ids)[row, pos]
    return result


def load_panels(tok):
    """Five queries per world, two demonstrations per key, one unqueried distractor key."""
    rings, _, stop = symbols(tok)
    c = cues(tok).tolist()
    keys = [(c[i], c[j]) for i in (0, 1, 4) for j in (2, 3)]
    require(len(set(keys)) == 6, "Ambiguous key vocabulary")
    rng = Random(6501)
    panels = {k: ([], []) for k in range(1, 6)}
    for i in range(12):
        source = rings[i % 4].tolist()
        target = rings[(i + 2) % 4].tolist()
        start = i // 4
        for world in range(16):
            order = rng.sample(keys, 6)
            displays = [(j, x) for j in range(6) for x in rng.sample(range(3), 2)]
            rng.shuffle(displays)
            # Balance all 32 bit patterns with complementary plays. Vary nuisance factors
            # independently of the number of rules, identically across the five levels.
            bits = [1] + [1 - 2 * ((world >> j) & 1) for j in range(4)]
            distractor = rng.choice((-1, 1))
            for k, (prompts, labels) in panels.items():
                direction = [bits[j % k] for j in range(5)] + [distractor]
                for j in range(5):
                    for sign in (-1, 1):
                        row = []
                        for key, x in displays:
                            end = (x + sign * direction[key]) % 3
                            row.extend((source[x], *order[key], source[end], stop))
                        prompts.append([*row, target[start], *order[j]])
                        labels.append(target[(start + sign * direction[j]) % 3])
    result = {}
    for k, (rows, labels) in panels.items():
        x, y = torch.tensor(rows), torch.tensor(labels)
        require(x.shape == (1920, 63) and not (x == y[:, None]).any(), "Invalid load panel")
        require(bool((routes(x)[0].sum(1) == 2).all()), "Unbalanced evidence")
        require(len(torch.unique(x, dim=0)) == len(x), "Duplicate load question")
        result[k] = (x, y)
    return result
