"""Fork A. Cross device and action identities independently of the fixed context."""

from copy import copy
from dataclasses import replace
from functools import lru_cache
from itertools import permutations, product

import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.data.worlds import DOMAINS
from dev_slm.memory.library import Scope

from .buttons_v41 import question, twins
from .contexts import Bank
from .curriculum import Trial
from .fork_a_health import PANELS, greedy
from .scan import cue_key, evidence
from .stream import Reading
from .supplied import LOOPS, target

COLORS = ("red", "blue")
EXTRA_NOUNS = ("chair", "rope", "tray", "trumpet")


def decode(model, tok, rows, states):
    return torch.cat(
        [
            greedy(model, tok, rows[i : i + 64], None if states is None else states[i : i + 64])
            for i in range(0, len(rows), 64)
        ]
    )


def cue_probe(model, tok, features, gold, device):
    """Measure P(to) at the shared comma before either continuation has appeared."""

    def observe(row):
        bank = Bank(row.scope)
        for i, r in enumerate(row.history):
            f = features(r)
            bank.observe(model.cell, replace(f, event=replace(f.event, uid=str(i))))
        return bank.current.h

    # A single constant derived from training-domain observations only, no fitting.
    constant = torch.stack([observe(e) for i in range(24) for e in twins(i, "train")]).mean(0)
    rows = [e for i in range(120) for e in twins(i, "development")]
    states = torch.stack([observe(e) for e in rows])
    prompts = [question(e, False).removesuffix(" I press") for e in rows]
    prompts = [torch.tensor(tok.encode(x)) for x in prompts]
    model.to(device)
    to_id = tok.encode(" to")
    if len(to_id) != 1:
        raise ValueError("Probe expects one goal cue token")
    out = {}
    for name, h in (
        ("off", None),
        ("real", states),
        ("constant", constant.expand_as(states)),
        ("opposite", states.view(-1, 2, 32, 16).flip(1).reshape_as(states)),
    ):
        values = []
        for i in range(0, len(rows), 48):
            view = copy(model)
            if h is not None:
                view.frozen_h = h[i : i + 48, None].to(device)
            part = prompts[i : i + 48]
            ids = pad_sequence(part, batch_first=True, padding_value=tok.pad_id).to(device)
            hidden = view.forward_hidden(ids, num_loops=LOOPS)[0]
            logits = model.embedder.project_logits(hidden[torch.arange(len(part)), [len(x) - 1 for x in part]])
            values.append(logits.float().softmax(-1)[:, to_id[0]].cpu())
        values = torch.cat(values)
        result = dict(p_to=float(values.mean()))
        expected = torch.tensor([target(tok, r.correct) for r in rows])
        for goal in (False, True):
            pred = decode(model, tok, [question(r, goal) for r in rows], h)
            correct = (pred == expected).all(1)
            result["goal" if goal else "plain"] = dict(
                correct=int(correct.sum()),
                both=int((correct[::2] & correct[1::2]).sum()),
                valid=int((pred[:, None] == gold).all(-1).any(-1).sum()),
            )
        out[name] = result
    return out


def evaluate(model, tok, *, device_split="development"):
    if model.training:
        raise ValueError("Expected frozen weights")
    device = model.cell.P.weight.device
    model.cpu()
    gold = torch.tensor([target(tok, c) for c in COLORS])
    if device_split not in ("train", "development", "extra"):
        raise ValueError("Development probes only")
    nouns = EXTRA_NOUNS if device_split == "extra" else [x.noun for x in DOMAINS[device_split]]

    @lru_cache(None)
    def feat(r):
        ids, ev = r.encode(tok, "e")
        cue = tuple(i for i in ids[: ev.cue_end] if i >= 16)
        x = torch.tensor(ids)
        raw = model.forward_prelude_hidden(x[None])[0].float()
        return evidence(model.cell, ev, raw[x >= 16], cue, cue_key(model, cue))

    addresses = {}
    valid = 0
    for panel, noun, button in product(PANELS, nouns, COLORS):
        r = Reading(panel, noun, button, True)
        a, b = feat(r), feat(replace(r, lit=False))
        valid += sum(x.event.action_span is not None for x in (a, b))
        if not torch.equal(a.address, b.address):
            raise ValueError("Outcome altered write address")
        addresses[panel, noun, button] = a.address
    groups = {k: [] for k in ("same_device", "same_action", "different_both")}
    for (p, d, a), key in addresses.items():
        for (q, e, b), other in addresses.items():
            if p == q and (d, a) < (e, b):
                group = "same_device" if d == e else "same_action" if a == b else "different_both"
                groups[group].append(key @ other)
    geometry = {}
    for key, values in groups.items():
        x = torch.stack(values)
        geometry[key] = dict(
            n=len(x),
            cos=float(x.mean()),
            abs_cos=float(x.abs().mean()),
            squared=float(x.square().mean()),
            near_parallel=int((x.abs() >= 0.95).sum()),
        )

    rows, hs = [], []
    stats = [[], [], [], []]
    for i, ((a, b), panel, order) in enumerate(product(permutations(nouns, 2), PANELS, permutations(COLORS, 2))):
        scope = Scope(f"device_conflict/development/{i}", "development", session="fixed")
        for left, right in product(COLORS, repeat=2):
            bank = Bank(scope)
            for noun, win in ((a, left), (b, right)):
                for c in order:
                    f = feat(Reading(panel, noun, c, win == c))

                    def capture(module, args, step):
                        # Read only the shared write, even with a second private update.
                        if args[1] is not bank.current.h:
                            return
                        stats[bank.cursor - 1].append(
                            torch.stack(
                                ((step.candidate.tanh().abs() > 0.99).float().mean(), step.saturated.float().mean())
                            )
                        )

                    handle = model.cell.register_forward_hook(capture)
                    try:
                        bank.observe(model.cell, replace(f, event=replace(f.event, uid=str(bank.cursor))))
                    finally:
                        handle.remove()
            if len(bank.slots) != 1:
                raise ValueError("Unexpected context change")
            for noun in (a, b):
                prompt = question(Trial(scope, "short", (), panel, noun, order, ""), True)
                rows.append(prompt)
                hs.append(bank.read_prompt(f.key, f.cue, prompt, soft=model.design.soft_read)[1])
    dynamics = []
    for group in stats:
        candidate, rate = torch.stack(group).mean(0).tolist()
        dynamics.append(dict(writes=len(group), candidate=candidate, rate=rate))
    model.to(device)
    guesses = decode(model, tok, rows, torch.stack(hs))
    choices = (guesses[:, None, :] == gold[None, :, :]).all(-1)
    valid_out = choices.any(-1)
    out = choices.long().argmax(-1).masked_fill(~valid_out, -1).view(-1, 4, 2)
    expected = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    hit = out == expected[None]
    conflict = hit[:, 1:3, :]
    decisions = dict(
        n=len(hit),
        valid=int(valid_out.sum()),
        both_conflicting=int(conflict.all(-1).sum()),
        both_matching=int(hit[:, [0, 3]].all(-1).sum()),
        first_conflict=int(conflict[:, :, 0].sum()),
        second_conflict=int(conflict[:, :, 1].sum()),
        all_four=int(hit.all(-1).all(-1).sum()),
        same_response=int((out[:, 1:3, 0] == out[:, 1:3, 1]).sum()),
    )
    if device_split in ("train", "extra"):
        return dict(geometry=geometry, decisions=decisions)
    model.cpu()
    cues = cue_probe(model, tok, feat, gold, device)
    return dict(valid_spans=valid, geometry=geometry, dynamics=dynamics, decisions=decisions, cues=cues)
