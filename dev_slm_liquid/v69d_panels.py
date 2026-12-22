"""Locked substitutions that preserve every non-cue token, group, display order and target."""

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v6_train import stories
from .v64_curriculum import cues, ranked_words
from .v64_eval import prompts
from .v65_seed import directions
from .v65_suffix_check import reserve
from .v66_eval import unseen
from .wheels import symbols


def assign(original, source, pool, seed, exclude=None):
    require(len(pool) == len(pool.unique()) == 100 and len(source) == 4, "Invalid cue vocabulary")
    gen = torch.Generator().manual_seed(seed)
    for _ in range(10000):
        words = pool[torch.randperm(100, generator=gen)].reshape(25, 4)
        if exclude is None or not (words[:, :, None] == exclude[:, None, :]).any():
            break
    else:
        raise ValueError("Unable to reassign cue sets")
    x = original.reshape(25, 96, 63)
    y = x.clone()
    for j, key in enumerate(source):
        y = torch.where(x == key, words[:, j, None, None], y)
    return y.reshape_as(original)


def panels(a, seeds):
    tok = load(a.tokenizer)
    text = stories(tok, a.cache, confirmation=True)[0]
    train, held, other = reserve(tok, text)
    last = unseen(ranked_words(tok, text), train, held, other)
    batch, y = prompts(tok, train, held)
    source = cues(tok)[:4]
    x = batch["original"]
    old = batch["held"]
    exclude = old.reshape(25, -1, 63)[:, :, -2:].reshape(25, -1)
    result = {"held": old}
    for (name, seed), pool in zip(seeds.items(), (held, other, last), strict=True):
        result[name] = assign(x, source, pool, seed, exclude if name == "shuffle" else None)
    rings = symbols(tok)[0]
    sign = directions(x, rings)
    mask = torch.isin(x, source)
    require(mask.sum(1).eq(26).all() and y.shape == (2400,), "Invalid grammar")
    for ids in result.values():
        require(
            torch.equal(ids != x, mask) and torch.equal(directions(ids, rings), sign) and not (ids == y[:, None]).any(),
            "Question drift",
        )
    require(len(torch.unique(torch.cat(list(result.values())), dim=0)) == 9600, "Repeated prompt")
    hashes = dict(labels=digest(y), prompts={k: digest(v) for k, v in result.items()})
    return result, y, hashes
