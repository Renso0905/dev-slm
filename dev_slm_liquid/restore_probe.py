"""Frozen counterfactuals for the two-panel return. No writes during selection."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache

import torch

from .buttons_v41 import twins
from .contexts import Bank
from .probe_buttons_v41 import free
from .scan import cue_key, evidence
from .stream import Reading, observations


def choose(bank, key, *, bonus, margin):
    """Intervene on the two decision constants, retaining the native raw floor."""
    values = sorted(
        (
            (float(s.prototype @ key) + bonus * (i == bank.active), float(s.prototype @ key), i)
            for i, s in bank.slots.items()
            if s.prototype is not None
        ),
        reverse=True,
    )
    if len(values) != 2 or bank.probe:
        raise ValueError("Expected two settled contexts")
    top, raw, slot = values[0]
    if raw < 0.8 or top - values[1][0] < margin or top == values[1][0]:
        return bank.active
    return slot


def exact_read(bank, cue, key):
    """Diagnostic only. An unambiguous literal last cue can override the native read."""
    matches = [i for i, slot in bank.slots.items() if cue and slot.signature and slot.signature[0] == cue]
    if len(matches) != 1 or bank.probe:
        return bank.read(key, soft=True)
    return matches[0], bank.slots[matches[0]].h


@torch.inference_mode()
def investigate(model, tok, count=120, *, detail=False):
    if model.training or model.cell.P.weight.device.type != "cpu":
        raise ValueError("Use a frozen CPU model")
    rows = [r for i in range(count) for r in twins(i, "development")]
    stats = Counter()
    states = defaultdict(list)
    controls = {"hard": (0.10, 0.15), "no_bonus": (0, 0.15), "no_margin": (0.10, 0), "nearest": (0, 0)}
    gaps = []
    reverse = []

    @lru_cache(None)
    def feature(r):
        ids, event = r.encode(tok, "event")
        cue = tuple(i for i in ids[: event.cue_end] if i >= 16)
        x = torch.tensor(ids)
        features = model.forward_prelude_hidden(x[None])[0].float()
        return evidence(model.cell, event, features[x >= 16], cue, cue_key(model, cue))

    def write(bank, r):
        f = feature(r)
        bank.observe(model.cell, replace(f, event=replace(f.event, uid=str(bank.cursor))))

    for i, row in enumerate(rows):
        bank = Bank(row.scope)
        b = observations(i // 2, "development")[1]
        for r in row.history:
            write(bank, r)
        states["immediate"].append(bank.current.h)
        a = bank.active
        for j in range(1, 17):
            write(bank, Reading(row.panel, "valve", "green", True))
            if detail and j in (1, 2, 4, 8):
                states[f"after_{j}"].append(bank.current.h)
        prior = bank.current.h.clone()
        states["retention"].append(prior)
        for _ in range(3):
            write(bank, Reading(b, "valve", "green", False))
        for r in row.history:
            write(bank, replace(r, panel=b, lit=not r.lit))
        if a == bank.active or bank.probe or len(bank.slots) != 2:
            raise ValueError("Panel switch did not occur")
        stats["saved"] += int(torch.equal(prior, bank.slots[a].h))
        states["forced_a"].append(bank.slots[a].h)
        states["forced_b"].append(bank.current.h)
        key = cue_key(model, tuple(tok.encode(row.panel)))
        other = cue_key(model, tuple(tok.encode(b)))
        selected, h = bank.read(key, soft=True)
        states["native"].append(h)
        stats["native"] += int(selected == a)
        stats["ambiguous"] += int(bank.match(key)[1])
        raw = float(bank.slots[a].prototype @ key)
        stats["floor_fail"] += int(raw < 0.8)
        gaps.append(raw - float(bank.current.prototype @ key))
        for mode, (bonus, margin) in controls.items():
            slot = choose(bank, key, bonus=bonus, margin=margin)
            if mode == "hard" and slot != selected:
                raise ValueError("Native selector mismatch")
            stats[mode] += int(slot == a)
            states[mode].append(bank.slots[slot].h)
        reverse.append(replace(row, panel=b, correct=next(c for c in row.options if c != row.correct)))
        states["stay"].append(bank.read(other, soft=True)[1])
        near = choose(bank, other, bonus=0, margin=0)
        stats["stay_nearest"] += int(near == bank.active)
        states["stay_nearest"].append(bank.slots[near].h)
        # Count spurious switches on a different, unobserved panel as a specificity control.
        unseen = next(p for p in ("Striped", "Dotted", "Plain", "Checked") if p not in (row.panel, b))
        absent = cue_key(model, tuple(tok.encode(unseen)))
        stats["unseen_switch"] += int(bank.match(absent)[0] != bank.active)
        stats["unseen_nearest_switch"] += int(choose(bank, absent, bonus=0, margin=0) != bank.active)
        if detail:
            slot, state = exact_read(bank, tuple(tok.encode(row.panel)), key)
            stats["exact"] += int(slot == a)
            states["exact"].append(state)
            slot, state = exact_read(bank, tuple(tok.encode(b)), other)
            stats["stay_exact"] += int(slot == bank.active)
            states["stay_exact"].append(state)
            slot, _ = exact_read(bank, tuple(tok.encode(unseen)), absent)
            stats["unseen_exact_switch"] += int(slot != bank.active)
    if detail:
        states = {
            k: v
            for k, v in states.items()
            if k.startswith("after_") or k in ("immediate", "retention", "exact", "stay_exact")
        }
    outcomes = {
        k: free(model, tok, reverse if k.startswith("stay") else rows, torch.stack(v)) for k, v in states.items()
    }
    return dict(
        histories=len(rows),
        routing=dict(stats),
        answers=outcomes,
        gap_quantiles=torch.tensor(gaps).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist(),
    )
