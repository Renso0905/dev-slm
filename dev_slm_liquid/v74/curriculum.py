"""Upgrade the original schedules without dropping v7.4 controls."""

import math
from dataclasses import asdict, dataclass, replace
from random import Random

import torch

from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v71.curriculum import acquisition_groups as acquisition_groups
from dev_slm_liquid.v71.curriculum import apply_pairs as apply_pairs
from dev_slm_liquid.v71.curriculum import schedule as original

from .spec import Options


def schedule(seed, steps=2304, *, variable=True, remap=True, assist=True, options=Options(explore=True)):
    for cursor, phase in enumerate(original(seed, steps, variable=variable, remap=remap, assist=assist)):
        policy = phase.options
        settings = replace(
            options,
            rounds=policy.rounds,
            policy=policy.policy,
            blend=policy.blend,
            cursor=cursor,
            coverage_scale=options.coverage_scale * max(0, 1 - 1.5 * cursor / steps),
        )
        yield replace(phase, options=settings)


def upgrade(options):
    return options if isinstance(options, Options) else Options(**asdict(options))


# One hundred equal-length windows. The historical balanced control uses 32.
MIX = dict(text=25, naming=10, relations=20, books=20, manuals=10, revision=8, analogy=5, replay=2)
BALANCED = dict(text=16, relations=16)


@dataclass(frozen=True)
class Window:
    """One contiguous visible sequence plus its final shifted token."""

    ids: tuple
    boundary: int
    book: Book = Book()
    cues: tuple = ()

    def episode(self, device, remap=None):
        if not 0 <= self.boundary < len(self.ids) - 1 <= 1024:
            raise ValueError("Bad window or cut")
        if self.book.scope and self.book.scope.split not in ("train", "reference"):
            raise ValueError("Evaluation book in curriculum")
        if remap and self.book.pages:
            raise ValueError("Paired cue remapping requires text-only games")
        ids = torch.tensor([remap.get(i, i) if remap else i for i in self.ids], device=device)
        y = ids[1:].clone()
        y[: self.boundary] = -100
        return ids[:-1], y, self.boundary, self.book


class Development:
    """A deterministic, resumable stream over prefiltered local training windows.

    Relations begin with eight adjacent opposite pairs in each source block.
    The withheld readiness panel never enters a training batch.
    """

    def __init__(self, sources, seed, steps=2304, *, symbols=(), balanced=False, **settings):
        self.seed = seed
        self.mix = BALANCED if balanced else MIX
        self.sources = sources
        self.symbols = tuple(symbols)
        self.phases = tuple(schedule(seed, steps, **settings))
        if len(set(symbols)) != len(symbols) or any(i < 16 for i in symbols):
            raise ValueError("Invalid alternate cue alphabet")
        if any(len(sources.get(k, ())) < n or len(sources[k]) % n for k, n in self.mix.items()):
            raise ValueError("Expected complete source blocks")
        sizes = {len(w.ids) for k in self.mix for w in sources[k]}
        if len(sizes) != 1:
            raise ValueError("Unequal token budget")
        self.positions = (sizes.pop() - 1) * sum(self.mix.values())

    def batch(self, cursor, device):
        if not 0 <= cursor < len(self.phases):
            raise ValueError("Outside planned updates")
        phase = self.phases[cursor]
        rng = Random(self.seed + cursor * 101)
        batch = []
        for name, count in self.mix.items():
            rows = self.sources[name]
            offset = (cursor * count) % len(rows)
            for i, w in enumerate(rows[offset : offset + count]):
                mapping = None
                if name == "relations" and i // 2 in phase.remap_pairs:
                    if not i % 2:
                        cues = w.cues
                        if (
                            not cues
                            or any(v < 16 for v in cues)
                            or len(set(cues)) != len(cues)
                            or set(cues) & set(self.symbols)
                            or len(cues) > len(self.symbols)
                        ):
                            raise ValueError("Missing or overlapping cue alphabets")
                        pair_map = dict(zip(cues, rng.sample(self.symbols, len(cues)), strict=True))
                    if w.cues != cues:
                        raise ValueError("Mismatched pair")
                    mapping = pair_map
                batch.append(w.episode(device, mapping))
        rng.shuffle(batch)
        return phase, batch

    def rate(self, cursor):
        n = len(self.phases)
        fraction = (cursor + 1) / n
        if fraction <= 0.05:
            return fraction / 0.05
        return 1.0 if fraction <= 0.85 else 0.05 + 0.95 * (1 + math.cos(math.pi * (fraction - 0.85) / 0.15)) / 2


@torch.no_grad()
def readiness(model, panel, tokenizer):
    if not panel:
        raise ValueError("Missing held-out readiness panel")
    was_training = model.training
    model.eval()
    try:
        correct = 0
        for w in panel:
            x = torch.tensor(w.ids[: w.boundary + 1], device=model.initial.device)
            r = model(x, w.boundary, w.book, Options(lexical=False), tokenizer=tokenizer)
            correct += int(model.probabilities(r)[-1].argmax()) == w.ids[w.boundary + 1]
        return dict(correct=correct, count=len(panel))
    finally:
        model.train(was_training)
