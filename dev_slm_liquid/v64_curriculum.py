"""Paired v6.4 curricula. Alter the conditional game half only, preserving all episode lengths."""

from random import Random

import torch

from .context_play import BATCH, FIRST, MOVES, SECOND, WIDTH
from .format_probe import LEXICONS
from .format_train import ALT_A, ALT_B
from .pass_report import require
from .wheels import symbols

ARMS = ("both", "remap", "copy")
TRAIN_SIZE = 1000
HELD_SIZE = 100


def cues(tok):
    return torch.tensor([tok.encode(" " + w)[0] for w in (*FIRST, *SECOND, *ALT_A, *ALT_B)])


def ranked_words(tok, text):
    rings, verbs, stop = symbols(tok)
    blocked = set(rings.flatten().tolist() + verbs.tolist() + [stop])
    for pair in LEXICONS:
        blocked.update(tok.encode(" " + word)[0] for axis in pair for word in axis)
    freq = torch.bincount(text.flatten()).tolist()
    eligible = []
    for i, n in enumerate(freq):
        if i in blocked or n < 5:
            continue
        word = tok.decode([i])
        if len(word) >= 3 and word.isalpha() and word.isascii() and tok.encode(" " + word) == [i]:
            eligible.append(i)
    return sorted(eligible, key=lambda i: (-freq[i], i))


def pools(tok, text):
    # Randomly reserve one of each eleven neighboring frequencies for new game roles.
    ranked = ranked_words(tok, text)[: TRAIN_SIZE + HELD_SIZE]
    require(len(ranked) == 1100, "Insufficient atomic story tokens")
    rng = Random(6400)
    train, held = [], []
    for i in range(0, len(ranked), 11):
        group = ranked[i : i + 11]
        held.append(group.pop(rng.randrange(11)))
        train.extend(group)
    return torch.tensor(train), torch.tensor(held)


def games(rows):
    # v6 interleaves the two halves of each old 32-window batch with stories.
    return rows[:, : BATCH // 2].reshape(-1, 8, 2, MOVES, 5)


def design(n, seed, pool):
    require(n % 4 == 0 and len(pool) >= 4, "Expected four curriculum quarters")
    gen = torch.Generator().manual_seed(seed + 64000)
    rank = torch.rand(n, 8, generator=gen).argsort(1)
    remap = rank < 4
    # Copy the first outcome on later visits to a cue pair. Half, quarter, quarter, none.
    quota = torch.tensor([2, 1, 1, 0]).repeat_interleave(n // 4)
    copy = rank % 4 < quota[:, None]
    rng = Random(seed + 64001)
    ids = pool.tolist()
    alphabet = torch.tensor([rng.sample(ids, 4) for _ in range(4 * n)])
    return remap, copy, alphabet


def roles(tok, prefix):
    # Role IDs 0,1 denote the two A cues, 2,3 the B cues. Aliases share their role.
    matches = prefix[..., None] == cues(tok)
    require(bool((matches.sum((-1, -2)) == 2).all()), "Missing cue")
    indices = matches.long().argmax(-1) % 4
    return torch.where(matches.any(-1), indices, -1)


def cells(role):
    a = (role == 0) | (role == 1)
    b = role >= 2
    require(bool(((a.sum(-1) == 1) & (b.sum(-1) == 1)).all()), "Invalid cue roles")
    return 2 * (role == 1).any(-1).long() + (role == 3).any(-1).long()


def curriculum(tok, rows, seed, train, held):
    require(rows.shape[1:] == (BATCH, WIDTH) and len(rows) % 6 == 0, "Expected mixed v6 batches")
    require(len(torch.unique(torch.cat((train, held)))) == len(train) + len(held), "Overlapping pools")
    active = torch.arange(len(rows)) % 6 < 4
    raw = games(rows)[active]
    require(not torch.isin(games(rows), held).any(), "Reserved cue in original games")
    require(torch.equal(raw[:, :, 0, :, :3], raw[:, :, 1, :, :3]), "Unpaired games")
    remap, copy, alphabet = design(len(raw), seed, train)
    prefix = raw[:, :, 0, :, :3]
    role = roles(tok, prefix)
    cell = cells(role)
    require(bool(((cell[..., None] == torch.arange(4)).sum(-2) == 3).all()), "Unbalanced cells")

    # Preserve move order and share one four-symbol dictionary across each pair of opposite plays.
    mapped = prefix.clone()
    idx = role[remap]
    letters = alphabet[torch.arange(len(alphabet))[:, None, None], idx.clamp_min(0)]
    mapped[remap] = torch.where(idx >= 0, letters, prefix[remap])
    decoded = mapped[remap][..., None] == alphabet[:, None, None, :]
    restored = torch.where(decoded.any(-1), decoded.long().argmax(-1), -1)
    require(torch.equal(restored, idx), "Noninvertible alphabet")

    # The first observation for each cue pair stays unchanged, then its outcome repeats.
    same = cell[..., :, None] == cell[..., None, :]
    first = same.long().argmax(-1)
    y = raw[..., 3]
    copied = y.gather(-1, first[:, :, None].expand_as(y))
    require(bool((copied[:, :, 0] != copied[:, :, 1]).all()), "Lost opposite outcomes")
    outcomes = torch.where(copy[:, :, None, None], copied, y)

    variants = {}
    for arm in ARMS:
        batch = rows.clone()
        moves = raw.clone()
        if arm != "copy":
            moves[..., :3] = mapped[:, :, None]
        if arm != "remap":
            moves[..., 3] = outcomes
        games(batch)[active] = moves
        require(torch.equal(games(batch)[active], moves), "Game write lost")
        require(torch.equal(batch[~active], rows[~active]), "Rehearsal changed")
        require(torch.equal(batch[:, 16:], rows[:, 16:]), "Story drift")
        require(not torch.isin(games(batch), held).any(), "Held-out game symbol")
        variants[arm] = batch
    stats = dict(
        conditional_pairs=remap.numel(),
        remapped_pairs=int(remap.sum()),
        copy_pairs=int(copy.sum()),
        both_pairs=int((remap & copy).sum()),
        alphabets=len(torch.unique(alphabet, dim=0)),
        cue_count=len(alphabet.unique()),
    )
    return variants, stats
