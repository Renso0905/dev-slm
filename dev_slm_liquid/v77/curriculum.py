"""Upgrade the original schedules without dropping v7.7 controls."""

import hashlib
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from random import Random

import torch

from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v71.curriculum import acquisition_groups as acquisition_groups
from dev_slm_liquid.v71.curriculum import apply_pairs as apply_pairs
from dev_slm_liquid.v71.curriculum import schedule as original

from .controls import ARMS
from .controls import policy as intervention_policy
from .decoder import accepts
from .planning import parse
from .spec import Options


def schedule(
    seed, steps=2304, *, variable=True, remap=True, assist=True, intervention="rows", options=Options(explore=True)
):
    if intervention not in ("rows", "starts", "learned"):
        raise ValueError("Unknown acquisition intervention")
    assist = assist and intervention != "learned"
    for cursor, phase in enumerate(original(seed, steps, variable=variable, remap=remap, assist=assist)):
        policy = phase.options
        settings = replace(
            options,
            rounds=policy.rounds,
            policy=intervention if policy.blend else "learned",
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
    min_rounds: int = 2

    def __post_init__(self):
        if self.min_rounds not in (2, 4, 6):
            raise ValueError("Unsupported dependency depth")

    @classmethod
    def from_text(cls, tok, prompt, continuation, book=Book(), **kwargs):
        prefix = tok.encode(prompt, add_bos=True)
        req = parse(prompt)
        n = (len(req.operands) + int(req.operator == "cooling")) if req else 2
        depth = next(k for k in (2, 4, 6) if k >= n)
        return cls(tuple(prefix + tok.encode(continuation)), len(prefix) - 1, book, min_rounds=depth, **kwargs)

    def episode(self, device, remap=None):
        if not 0 <= self.boundary < len(self.ids) - 1 <= 1024:
            raise ValueError("Bad window or cut")
        if self.book.pages and not self.book.scope:
            raise ValueError("Unscoped training book")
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

    Relations are always drawn in adjacent opposite pairs.
    The withheld readiness panel never enters a training batch.
    """

    def __init__(self, sources, seed, steps=2304, *, symbols=(), balanced=False, positions=16384, **settings):
        self.seed = seed
        self.mix = BALANCED if balanced else MIX
        self.sources = {k: tuple(sources.get(k, ())) for k in self.mix}
        self.symbols = tuple(symbols)
        self.phases = tuple(schedule(seed, steps, **settings))
        if len(set(symbols)) != len(symbols) or any(i < 16 for i in symbols):
            raise ValueError("Invalid alternate cue alphabet")
        if any(len(self.sources[k]) < n for k, n in self.mix.items()) or len(self.sources["relations"]) % 2:
            raise ValueError("Expected sufficient sources and complete relation pairs")
        shapes = {(len(w.ids) - 1, w.boundary) for pool in self.sources.values() for w in pool}
        if len(shapes) != 1:
            raise ValueError("Match window widths and scored masks")
        width, cut = shapes.pop()
        if not 0 <= cut < width <= 1024 or positions <= 0 or positions % (2 * width):
            raise ValueError("Position budget must fit whole pairs")
        self.count = positions // width
        self.positions = positions
        self.targets = self.count * (width - cut)
        # A 100-window rotating block for development, 32 for Balanced.
        # Keep every relation pair together, including across batch boundaries.
        rest = [k for k, n in self.mix.items() if k != "relations" for _ in range(n)]
        Random(seed).shuffle(rest)
        stride = sum(self.mix.values()) // self.mix["relations"]
        pattern = []
        for i in range(sum(self.mix.values()) // 2):
            pattern.extend(["relations"] * 2 if i % stride == 0 else [rest.pop(), rest.pop()])
        # The partial last block must never round authorized replay up.
        self.pattern = tuple(pattern)
        self.limit = len(self.phases) * self.count
        self.max_replay = self.limit * self.mix.get("replay", 0) // len(self.pattern)
        h = hashlib.sha256()
        for key, rows in self.sources.items():
            for w in rows:
                h.update(repr((key, w.ids, w.boundary, w.cues, w.min_rounds, w.book.version)).encode())
        self.source_digest = h.hexdigest()
        self.identity = hashlib.sha256(
            repr((self.source_digest, self.pattern, seed, positions, self.symbols, self.phases)).encode()
        ).hexdigest()

    def layout(self, cursor):
        if not 0 <= cursor < len(self.phases):
            raise ValueError("Outside planned updates")
        cycles, start = divmod(cursor * self.count, len(self.pattern))
        offset = Counter({k: cycles * n for k, n in self.mix.items()})
        offset.update(self.pattern[:start])
        batch = []
        for i in range(self.count):
            key = self.pattern[(start + i) % len(self.pattern)]
            if key == "replay" and offset[key] >= self.max_replay:
                key = "text"
            batch.append((key, offset[key] % len(self.sources[key])))
            offset[key] += 1
        return batch

    def batch(self, cursor, device):
        layout = self.layout(cursor)
        phase = self.phases[cursor]
        minimum = max(self.sources[k][i].min_rounds for k, i in layout)
        phase = replace(phase, options=replace(phase.options, rounds=max(minimum, phase.options.rounds)))
        rng = Random(self.seed + cursor * 101)
        pair_count = sum(k == "relations" for k, _ in layout) // 2
        remapped = (
            tuple(sorted(rng.sample(range(pair_count), (pair_count + cursor % 2) // 2))) if phase.remap_pairs else ()
        )
        phase = replace(phase, remap_pairs=remapped)
        batch = []
        pair = -1
        for key, i in layout:
            w = self.sources[key][i]
            mapping = None
            if key == "relations":
                if not i % 2:
                    pair += 1
                if pair in remapped:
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
def readiness(model, panel, tokenizer, options=Options()):
    if not panel:
        raise ValueError("Missing held-out readiness panel")
    was_training = model.training
    model.eval()
    try:
        correct = exact = verified = abstained = wrong = 0
        for w in panel:
            x = torch.tensor(w.ids[: w.boundary + 1], device=model.initial.device)
            base = replace(options, rounds=max(options.rounds, w.min_rounds), explore=False, policy="learned", blend=0)
            r = model(x, w.boundary, w.book, replace(base, lexical=False), tokenizer=tokenizer)
            # Count actual grounded releases independently of top-1 vocabulary accuracy.
            expected_ids = w.ids[w.boundary + 1 :]
            out = []
            cached = None
            for _ in range(min(64, 1025 - len(x))):
                seq = torch.cat((x, x.new_tensor(out)))
                cached = model(
                    seq,
                    w.boundary,
                    w.book,
                    replace(base, grounded=True, adaptive=True),
                    cache=cached,
                    tokenizer=tokenizer,
                )
                if cached.action != "answer" or (base.explain and not cached.proof):
                    break
                chunk, _ = model.decoder.choose(model, cached, 64 - len(out))
                out.extend(chunk)
                if accepts(cached, tokenizer, out) or len(out) >= 64 or out[-1] == tokenizer.eos_id:
                    break
                if not (cached.proof and base.generate_conclusions) and tuple(out) != cached.support.tokens[: len(out)]:
                    break
            if cached and accepts(cached, tokenizer, out):
                if tuple(out) == tuple(expected_ids):
                    verified += 1
                else:
                    wrong += 1
            else:
                abstained += 1
            correct += int(model.probabilities(r)[-1].argmax()) == w.ids[w.boundary + 1]
            prefix = list(w.ids[: w.boundary + 1])
            for expected in w.ids[w.boundary + 1 :]:
                current = model(
                    torch.tensor(prefix, device=x.device),
                    w.boundary,
                    w.book,
                    replace(base, lexical=False, path_copy=False, traversal=False, composition=False, explain=False),
                    tokenizer=tokenizer,
                )
                predicted = int(model.probabilities(current)[-1].argmax())
                if predicted != expected:
                    break
                prefix.append(predicted)
            else:
                exact += 1
        return dict(
            correct=correct,
            count=len(panel),
            unaided_exact=exact,
            grounded_exact=verified,
            other_releases=wrong,
            withheld=abstained,
        )
    finally:
        model.train(was_training)


def matched_arms(sources, seed, **settings):
    """Run a common budget contract before constructing any optimizer."""
    arms = {
        arm: Development(
            sources, seed, balanced=arm == "balanced", intervention="rows" if arm == "balanced" else arm, **settings
        )
        for arm in ("balanced", "learned", "rows", "starts")
    }
    if len({(a.positions, a.targets, len(a.phases)) for a in arms.values()}) != 1:
        raise ValueError("Training budgets diverged")
    return arms


def controlled_streams(sources, seed, *, arms=tuple(ARMS), **settings):
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Provide distinct controls")
    runs = {
        arm: Development(
            sources, seed, options=intervention_policy(arm, Options(explore=True)), intervention="learned", **settings
        )
        for arm in arms
    }
    ledgers = {(a.source_digest, a.pattern, a.positions, a.targets, a.symbols, len(a.phases)) for a in runs.values()}
    if len(ledgers) != 1:
        raise ValueError("Mismatched inputs or targets")
    return runs
