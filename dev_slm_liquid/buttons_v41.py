"""Paired two-button event histories. Only the demonstrated continuation is scored."""

from copy import copy
from random import Random

import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm.train.development import digest, seed
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

from .compare_v4 import visible_batch
from .contexts import CODES, Bank
from .curriculum import Trial
from .scan import evidence
from .stream import Reading, observations
from .supplied import LOOPS, TOKENIZER, target
from .supplied import loss as fact_loss


def twins(index, split):
    a, _, _, _, _, noun = observations(index, split)
    buttons = ("red", "blue")
    if Random(seed("order", split, index)).getrandbits(1):
        buttons = buttons[::-1]
    scope = Scope(f"two/{split}/{index}", split, session="" if split == "train" else "fixed")
    for winner in buttons:
        history = tuple(Reading(a, noun, b, b == winner) for b in buttons)
        yield Trial(scope, "short", history, a, noun, buttons, winner)


def question(row, goal):
    cue = " to light the indicator" if goal else ""
    return f"{row.panel} panel. At the {row.device},{cue} I press"


def opening(model, tok, rows):
    """Batch the first two writes of independent empty banks. No prior counts or splits."""
    cell = model.cell
    device = cell.P.weight.device
    encoded = [r.encode(tok, str(i)) for e in rows for i, r in enumerate(e.history)]
    if any(len(e.history) != 2 or any(r.panel != e.panel for r in e.history) for e in rows):
        raise ValueError("Expected paired single-panel openings")
    codes = torch.stack([CODES[Bank(e.scope).order[0]] for e in rows]).to(device)
    seq = [torch.tensor(ids) for ids, _ in encoded]
    raw = model.forward_prelude_hidden(pad_sequence(seq, batch_first=True, padding_value=tok.pad_id).to(device))
    items = []
    for row, (ids, event) in zip(raw, encoded, strict=True):
        visible = [i for i, v in enumerate(ids) if v >= 16]
        cue = tuple(v for v in ids[: event.cue_end] if v >= 16)
        # The opening cue is a causal prefix and therefore has the same features in isolation.
        key = torch.nn.functional.normalize(cell.P(row[: len(cue)].mean(0).float()), dim=-1)
        items.append(evidence(cell, event, row[visible], cue, key))
    h = cell.initial_state().expand(len(rows), -1, -1)
    keys = []
    for i in (0, 1):
        k = torch.stack([x.address for x in items[i::2]])
        x = torch.stack([x.x for x in items[i::2]])
        h = cell(x, h, address=k, code=codes).h
        keys.append(k)
    similarity = (keys[0] * keys[1]).sum(-1)
    return h, similarity, sum(map(len, seq))


def button_loss(model, tok, rows, goal, coefficient):
    if any(
        e.scope.split != "train" or e.scope.session or [r.button for r in e.history if r.lit] != [e.correct]
        for e in rows
    ):
        raise ValueError("Only training demonstrations with one observed success")
    h, cos, observed = opening(model, tok, rows)
    view = copy(model)
    view.frozen_h = h[:, None]
    ids, labels = [], []
    for e in rows:
        prompt = [*tok.encode(question(e, goal)), *tok.reg_ids]
        word, stop = target(tok, e.correct)
        ids.append(torch.tensor([*prompt, word]))
        labels.append(torch.tensor([-100] * (len(prompt) - 1) + [word, stop]))
    x = pad_sequence(ids, batch_first=True, padding_value=tok.pad_id).to(h.device)
    y = pad_sequence(labels, batch_first=True, padding_value=-100).to(h.device)
    with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=h.is_cuda):
        nll, _ = view.compute_loss(x, y, num_loops=LOOPS, checkpoint_loops=False)
    # Optional geometry-only regularizer. Both actions are distinct and directly observed.
    return nll + coefficient * cos.square().mean(), nll.detach(), sum(map(len, ids)), observed


def train_buttons(model, tok, name, device, steps, size, path, *, joint=False):
    model.to(device).train()
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1, new_branch=model.cell)
    schedule = WSDSchedule(steps, max(1, steps // 20), steps // 5)
    stream, positions, sources, curve = "", 0, 0, []
    coefficient = 0.05 if name == "penalty" else 0.0
    recent = []
    for step in range(steps):
        opt.zero_grad()
        opt.set_lr_multiplier(schedule.lr_multiplier(step))
        index = step // 2 if joint else step
        if joint and step % 2:
            rows = visible_batch(index, size, steps // 2)
            stream = digest([stream, "facts", repr(rows)])
            loss, tokens, observed = fact_loss(model, tok, rows)
            nll = loss.detach()
        else:
            goal = bool(index % 2)
            rows = [e for j in range(size // 2) for e in twins(index * (size // 2) + j, "train")]
            stream = digest([stream, goal, repr(rows)])
            loss, nll, tokens, observed = button_loss(model, tok, rows, goal, coefficient)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        positions += tokens
        sources += observed
        recent.append(float(nll))
        if not step or (step + 1) % 100 == 0 or step + 1 == steps:
            curve.append(dict(step=step + 1, mean_nll=sum(recent) / len(recent), batches=len(recent)))
            print(name, curve[-1], flush=True)
            recent.clear()
    stats = dict(
        arm=name,
        seed=model.seed,
        loops=LOOPS,
        steps=steps,
        size=size,
        stream=stream,
        tokenizer=TOKENIZER,
        input_positions=positions,
        evidence_tokens=sources,
        ntp_targets=steps * size * 2,
        coefficient=coefficient,
        curve=curve,
        fingerprint=_fingerprint(model),
        parameters=model.counts()["inference_total"],
    )
    with path.open("xb") as f:
        torch.save(dict(weights=model.state_dict(), stats=stats), f)
