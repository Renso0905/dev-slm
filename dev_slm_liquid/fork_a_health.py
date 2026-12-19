"""Offline controller probes. No labels, gradients or fitted decoders enter an arm."""

import argparse
import json
from copy import copy
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.data.worlds import DOMAINS
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm.tokenizer import DevelopmentalTokenizer

from . import state_probe as probe
from .curriculum import LOOPS, Trial, trial, window_state
from .fork_a import CHECKS, DESIGNS, STEPS, load, prompt
from .gates import matched
from .session import Record, Session
from .stream import Reading

PANELS = ("Plain", "Dotted", "Striped", "Checked")


def regimes(split):
    """Cross panel, first/second regime, and valve polarity. The final observations are matched."""
    if split not in ("train", "development"):
        raise ValueError("Synthetic diagnostics only")
    for d, domain in enumerate(DOMAINS[split]):
        for i, (a, b) in enumerate(permutations(PANELS, 2)):
            scope = Scope(f"regime/{split}/{d}/{i}", split, session="health" if split == "development" else "")
            buttons = probe.COLORS[d:] + probe.COLORS[:d]
            for polarity in (False, True):
                history = ()
                for panel, regime in ((a, polarity), (b, not polarity)):
                    history += (Reading(panel, "valve", buttons[2], regime),) * 9
                    history += (
                        Reading(panel, domain.noun, buttons[0], True),
                        Reading(panel, domain.noun, buttons[1], False),
                    )
                    e = Trial(scope, "regime", history, panel, domain.noun, buttons[:2], buttons[0])
                    yield e, PANELS.index(panel), PANELS.index(b if panel == a else a), int(regime)


def context_probe(model, tok):
    def collect(split):
        rows = list(regimes(split))
        x = torch.stack([window_state(model, tok, e) for e, *_ in rows])
        y = torch.tensor([labels for _, *labels in rows])
        return x, y

    x, y = collect("train")
    z, t = collect("development")
    panel = probe.ridge(x, y[:, 0], z, len(PANELS))
    polarity = probe.ridge(x, y[:, 2], z, 2)
    choices = t[:, :2].sort(dim=1).values
    return dict(
        n=len(z),
        panel_four_way=probe.accuracy(panel, t[:, 0]),
        panel_pair=probe.accuracy(panel.gather(1, choices), (choices[:, 1] == t[:, 0]).long()),
        valve_regime=probe.accuracy(polarity, t[:, 2]),
    )


def greedy(model, tok, texts, states):
    """Two unconstrained token decisions. A valid response must be one button plus newline."""
    device = model.embedder.logit_gain.device
    ids = [torch.tensor([*tok.encode(text), *tok.reg_ids]) for text in texts]
    view = copy(model)
    if states is not None:
        view.frozen_h = states.to(device)[:, None]
    tokens = []
    for _ in range(2):
        batch = pad_sequence(ids, batch_first=True, padding_value=tok.pad_id).to(device)
        hidden = view.forward_hidden(batch, num_loops=LOOPS)[0]
        end = hidden[torch.arange(len(ids)), [len(s) - 1 for s in ids]]
        logits = model.embedder.project_logits(end).float().cpu()
        choice = logits.argmax(1)
        tokens.append(choice)
        ids = [torch.cat((s, c[None])) for s, c in zip(ids, choice, strict=True)]
    return torch.stack(tokens, dim=1)


def action_test(model, tok, examples, h, visible, goal):
    outputs = []
    for start in range(0, len(examples), 16):
        sl = slice(start, start + 16)
        texts = [prompt(e, visible=visible, goal=goal)[1] for e in examples[sl]]
        outputs.append(greedy(model, tok, texts, None if h is None else h[sl]))
    answer, stop = torch.cat(outputs).T
    options = torch.tensor([[probe.token(tok, c) for c in e.options] for e in examples])
    expected = torch.tensor([probe.token(tok, e.correct) for e in examples])
    valid = (answer[:, None] == options).any(1) & (stop == tok.token_to_id("\n"))
    correct = valid & (answer == expected)
    result = dict(
        n=len(answer), valid=int(valid.sum()), correct=int(correct.sum()), accuracy=float(correct.double().mean())
    )
    if not visible:
        # In the hidden conditions only the state changes between siblings.
        result.update(
            flips=int((valid[::2] & valid[1::2] & (answer[::2] != answer[1::2])).sum()),
            both_correct=int((correct[::2] & correct[1::2]).sum()),
        )
    return result


def choices(model, tok, examples, states):
    simple = [replace(e, scene="short", history=e.history[:2]) for e in examples]
    results = {}
    for name, h in (("off", None), ("on", states.get(0))):
        if name == "on" and h is None:
            continue
        results[name] = {}
        for label, rows, v, state in (
            ("visible", simple, True, h),
            ("hidden", simple, False, h),
            ("renewal", examples, False, states.get("return") if h is not None else None),
        ):
            for goal in (True, False):
                results[name][label + ("_goal" if goal else "_plain")] = action_test(model, tok, rows, state, v, goal)
    return results


def switches(model, tok):
    """The original six-record prompts, plus a direct check on false and true splits."""
    results = {}
    for scenario in (0, 1):
        examples = [trial(2, 6 * (j // 2) + 2 * scenario + j % 2, "development") for j in range(16)]
        states = []
        splits = pending = 0
        for e in examples:
            if model.cell:
                session = Session(model, tok, e.scope)
                for j, r in enumerate(e.history):
                    session._advance(session.bank, Record(e.scope, str(j), "log", 1, r))
                splits += int(len(session.bank.slots) > 1)
                pending += int(session.bank.probe is not None)
                states.append(window_state(model, tok, e))
        outputs = greedy(model, tok, [e.prompt() for e in examples], torch.stack(states) if states else None)
        answers = torch.tensor([probe.token(tok, e.correct) for e in examples])
        correct = (outputs[:, 0] == answers) & (outputs[:, 1] == tok.token_to_id("\n"))
        metrics = dict(n=len(examples), correct=int(correct.sum()))
        if model.arm == "BACA":
            metrics.update(splits=splits, pending=pending)
        results[examples[0].scene] = metrics
    return results


def simple_margin(model, tok, held, states):
    scores = []
    base = []
    for i in range(0, len(held), 16):
        sl = slice(i, i + 16)
        base.append(probe.prefill(model, tok, held[sl], reset=True))
        scores.append(probe.prefill(model, tok, held[sl], states[0][sl], reset=True) if states else base[-1])
    options = torch.tensor([[probe.token(tok, c) for c in e.options] for e in held])
    return probe.summarize_logits(torch.cat(scores), torch.cat(base), options)


def trace(directory, name, tok):
    rows = []
    for step in CHECKS:
        model, metrics = load(directory, name, step)
        point = dict(step=step, loss=metrics["loss"])
        if model.cell:
            stats = probe.writing(model, tok)
            point.update(
                saturated=stats["candidate_abs_above_099"],
                clamped=stats["rate_clipped"],
                outcome_contrast=stats["state_relative_change"],
            )
        rows.append(point)
    return rows


@torch.no_grad()
def measure(directory, name, tok, device):
    model, metrics = load(directory, name, STEPS)
    before = _fingerprint(model)
    result = dict(**metrics, fingerprint=before, checkpoints=trace(directory, name, tok))
    costs = {"zero": None}
    states = {}
    if model.cell:
        result["context"] = context_probe(model, tok)
        train = probe.trajectory_states(model, tok, "train")
        test = probe.trajectory_states(model, tok, "development")
        held, states, result["routing"] = test
        result["binding"] = probe.retention(model, train, test)
        returned = states["return"]
        constant = train[1]["return"].mean(0).expand_as(returned)
        costs.update(
            actual=returned,
            constant=constant,
            throughout=constant,
            opposite=returned.reshape(-1, 2, 32).flip(1).reshape_as(returned),
        )
        delta = model.cell.residual(returned)
        result["common_energy_fraction"] = (probe.rms(delta.mean(0)) / probe.rms(delta)) ** 2
    else:
        held = [e for e, _ in probe.pairs("development")]
    model.to(device)
    result["switches"] = switches(model, tok)
    result["simple_margin"] = simple_margin(model, tok, held, states)
    result["actions"] = choices(model, tok, held, states)
    result["interventions"] = probe.interventions(model, tok, held, states)
    syntax = probe.goal_cost(model, tok, held, costs)
    if model.cell:
        syntax["legacy_goal_only"] = syntax.pop("actual")
        syntax["current"] = probe.goal_cost(model, tok, held, {"throughout": states["return"]})["throughout"]
    result["syntax"] = syntax
    if _fingerprint(model.cpu()) != before:
        raise ValueError("Diagnostics changed the model")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer")
    p.add_argument("directory", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--arms", nargs="+", choices=DESIGNS, default=["U", "BACA", "BLC", "anchor"])
    args = p.parse_args()
    if sha(args.tokenizer) != TOKENIZER:
        p.error("Expected the V8K tokenizer")
    tok = DevelopmentalTokenizer.load(args.tokenizer)
    report = {name: measure(args.directory, name, tok, args.device) for name in args.arms}
    matched(report)
    print(json.dumps(report, indent=2, allow_nan=False))
