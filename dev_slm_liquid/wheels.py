"""Developmental observations for a hidden-direction game. Only forward moves are recorded."""

import torch

RINGS = (("red", "green", "blue"), ("gold", "black", "white"), ("one", "two", "three"), ("sun", "moon", "star"))
BATCH = 64
BEATS = 8
STEPS = 512
LOOPS = 4


def symbols(tok):
    def one(s):
        ids = tok.encode(s)
        if len(ids) != 1:
            raise ValueError("Expected an atomic game word")
        return ids[0]

    rings = torch.tensor([[one(" " + w) for w in ring] for ring in RINGS])
    moves = torch.tensor([one(" then"), one(" hold")])
    stop = one("\n")
    if len({*rings.flatten().tolist(), *moves.tolist(), stop}) != 15:
        raise ValueError("Ambiguous game vocabulary")
    return rings, moves, stop


def episodes(tok, seed, steps=STEPS):
    """Show paired, opposite plays. The null permutes complete observations between twins.

    Adjacent wheels only. Each play has a shared direction with occasional slips.
    No prediction request, hidden state, chain, answer key or target mask is serialized.
    """
    rings, moves, stop = symbols(tok)
    rng = torch.Generator().manual_seed(seed + 3917)
    shape = (steps, BATCH // 2, 1, BEATS)

    def sample(n):
        return torch.randint(n, shape, generator=rng)

    origin = torch.randint(4, (*shape[:-1], 1), generator=rng)
    wheel = (origin + sample(2)) % 4
    start = sample(3)
    hold = sample(5) == 0
    flip = sample(16) == 0
    direction = torch.tensor([-1, 1]).view(1, 1, 2, 1)
    shift = direction * (1 - 2 * flip.long()) * (~hold).long()
    end = rings[wheel, (start + shift) % 3]
    common = (rings[wheel, start], moves[hold.long()])

    def render(outcome):
        return torch.stack((*(x.expand_as(end) for x in common), outcome, torch.full_like(end, stop)), -1).reshape(
            steps, BATCH, -1
        )

    return {"shared": render(end), "independent": render(torch.where(sample(2).bool(), end.flip(2), end))}


def stream(tok, seed, extended):
    first = episodes(tok, seed)
    if not extended:
        return first
    more = episodes(tok, seed + 10000, steps=2 * STEPS)
    return {k: torch.cat((first[k], more[k])) for k in first}
