"""Forward-only observations. Neither a mapping nor a query is serialized for training."""

import torch

from .wheels import symbols

FIRST = ("up", "down")
SECOND = ("day", "night")
STEPS = 768
BATCH = 32
MOVES = 12
WIDTH = 5 * MOVES
CALIBRATE = 12


def plays(tok, seed, steps=STEPS + CALIBRATE):
    rings, _, newline = symbols(tok)
    cues = [tok.encode(" " + word) for word in (*FIRST, *SECOND)]
    if any(len(w) != 1 for w in cues) or len({*rings.flatten().tolist(), *(w[0] for w in cues), newline}) != 17:
        raise ValueError("Expected distinct atomic context words")
    first, second = torch.tensor(cues).view(2, 2)
    gen = torch.Generator().manual_seed(seed + 48411)
    n = steps * BATCH // 2

    def sample(bound, width):
        return torch.randint(bound, (n, width), generator=gen)

    def shuffle(values):
        idx = torch.rand(n, MOVES, generator=gen).argsort(1)
        return values.expand(n, -1).gather(1, idx)

    cells = shuffle(torch.arange(4).repeat(3))
    wheel = (sample(4, 1) + shuffle(torch.arange(MOVES) % 2)) % 4
    start = sample(3, MOVES)
    a, b = cells // 2, cells % 2
    active = torch.where(sample(2, 1).bool(), a, b)
    orientation = (1 - 2 * sample(2, 1)) * (1 - 2 * active)
    distance = orientation[:, None] * torch.tensor([-1, 1])[None, :, None]
    end = rings[wheel[:, None], (start[:, None] + distance) % 3]
    independent = torch.where(sample(2, MOVES)[:, None].bool(), end.flip(1), end)

    def render(last):
        common = (rings[wheel, start], first[a], second[b])
        tokens = [x[:, None].expand_as(last) for x in common]
        rows = torch.stack([*tokens, last, torch.full_like(last, newline)], -1)
        return rows.view(steps, BATCH, WIDTH)

    return {"coherent": render(end), "null": render(independent)}


def rehearsal(tok, seed):
    """More forward observations of the old game, with 15 moves to match the 60-token window."""
    rings, moves, newline = symbols(tok)
    gen = torch.Generator().manual_seed(seed + 62418)

    def sample(n, width=WIDTH // 4):
        return torch.randint(n, (STEPS, BATCH, width), generator=gen)

    wheel = (sample(4, 1) + sample(2)) % 4
    x = sample(3)
    hold = sample(5) == 0
    step = (1 - 2 * sample(2, 1)) * (1 - 2 * (sample(16) == 0).long()) * (~hold).long()
    return torch.stack(
        (rings[wheel, x], moves[hold.long()], rings[wheel, (x + step) % 3], torch.full_like(x, newline)), -1
    ).flatten(2)


def extended_stream(tok, seed, *, review, shuffle):
    key = "null" if shuffle else "coherent"
    prefix = plays(tok, seed)[key][:STEPS]
    rest = plays(tok, seed + 15000, 2 * STEPS)[key]
    rows = torch.cat((prefix, rest))
    if review:
        # The other two of every three batches are identical across replay and new-only arms.
        rows[2::3] = rehearsal(tok, seed)
    return rows
