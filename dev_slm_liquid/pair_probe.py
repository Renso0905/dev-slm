"""Exploratory device-pair transfer at fixed vocabulary. CPU FP32 evaluation."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import combinations, product
from random import Random

import torch

from dev_slm.memory.library import Scope
from dev_slm.train.development import seed

from .buttons_v41 import question
from .contexts import CODES, Bank
from .curriculum import Trial
from .fork_a_health import PANELS
from .scan import cue_key, evidence
from .stream import Reading
from .study_v412 import BUTTONS, LONG, SHORT, probe_rows
from .supplied import target
from .verify_actions import decode


def coverage():
    seen = Counter(frozenset(r.device for r in probe_rows("wide", i, "buttons")[:2]) for i in range(200))
    pairs = list(combinations(SHORT + LONG, 2))
    Random(seed("pair-probe", 412)).shuffle(pairs)
    for i, pair in enumerate(pairs):
        yield pair, PANELS[i % len(PANELS)], seen[frozenset(pair)]


@torch.inference_mode()
def pairs(model, tok):
    if model.training or model.cell.P.weight.device.type != "cpu":
        raise ValueError("Frozen CPU model required")
    cell = model.cell

    @lru_cache(None)
    def item(r):
        ids, event = r.encode(tok, "reading")
        cue = tuple(i for i in ids[: event.cue_end] if i >= 16)
        x = torch.tensor(ids)
        raw = model.forward_prelude_hidden(x[None])[0]
        return evidence(cell, event, raw[x >= 16], cue, cue_key(model, cue))

    histories = []
    prompts = []
    labels = []
    blocks = []
    codes = []
    references = {}
    for i, (pair, panel, frequency) in enumerate(coverage()):
        group = "seen" if frequency else ("long" if all(n in LONG for n in pair) else "new")
        scope = Scope(f"probe412/pair/{i}", "development", session="fixed")
        for order, devices in product((BUTTONS, BUTTONS[::-1]), (pair, pair[::-1])):
            for wins in product(BUTTONS, repeat=2):
                history = [
                    item(Reading(panel, d, b, b == w)) for d, w in zip(devices, wins, strict=True) for b in order
                ]
                bank = Bank(scope)
                if len(histories) % 121 == 0:
                    for f in history:
                        bank.observe(cell, replace(f, event=replace(f.event, uid=str(bank.cursor))))
                    if len(bank.slots) != 1:
                        raise ValueError("Unexpected split")
                    references[len(histories)] = bank.current.h
                codes.append(CODES[bank.order[0]])
                histories.append(history)
                labels.append(wins)
                blocks.append(group)
                prompts.extend(question(Trial(scope, "short", (), panel, d, order, ""), True) for d in devices)
    h = cell.initial_state().expand(len(histories), -1, -1)
    for step in zip(*histories, strict=True):
        h = cell(
            torch.stack([r.x for r in step]), h, address=torch.stack([r.address for r in step]), code=torch.stack(codes)
        ).h
    for j, ref in references.items():
        torch.testing.assert_close(h[j], ref, rtol=1e-4, atol=1e-5)
    pred = decode(model, tok, prompts, h.repeat_interleave(2, dim=0)).view(-1, 2, 2)
    gold = torch.tensor([[target(tok, w) for w in row] for row in labels])
    hit = (pred == gold).all(-1).all(-1).tolist()
    stats = defaultdict(Counter)
    for group, (a, b), ok in zip(blocks, labels, hit, strict=True):
        task = "matching" if a == b else "conflicts"
        stats[group][task + "_n"] += 1
        stats[group][task] += int(ok)
    return dict(stats)
