"""Read-only probes of the fixed 2M pilot. No probe is attached to the model."""

import argparse
import json
from copy import copy
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.data.worlds import DOMAINS
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import MemoryManager, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer

from .architecture import Architecture
from .contexts import CODES, Bank, Evidence
from .curriculum import LOOPS, Trial, fit, trial
from .experiment import classify
from .gates import ask, matched
from .liquid import Calibration
from .model import scratch
from .scan import cue_key, pool
from .session import Record, Session
from .stream import Reading

ARMS = ("U", "BACA", "BLC", "anchor")
COLORS = ("red", "blue", "green", "white")
LAGS = (0, 1, 4, 8, 9, 16, 32, "return")


def replay(tok, device, directory):
    """Recreate the selected unrotated parent once. Never replace existing weights."""
    directory.mkdir(parents=True, exist_ok=False)
    base, first = fit(tok, "U", False, device, 320, 16)
    for name in ARMS:
        m, metrics = fit(
            tok,
            "BACA" if name == "anchor" else name,
            False,
            device,
            48,
            6,
            backbone=base,
            design=Architecture(condition_anchor=name == "anchor"),
        )
        with (directory / f"{name}.pt").open("xb") as f:
            torch.save(
                dict(
                    weights=m.state_dict(),
                    calibration=asdict(m.calibration) if m.calibration else None,
                    first=first,
                    metrics=metrics,
                ),
                f,
            )


def load_arm(directory, name):
    saved = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
    original = json.loads((Path(__file__).parents[1] / "reports/bi_liquid_fixed_gates.json").read_text())
    matched(dict(parent=saved["first"], reference=original["gate1"]["False"]))
    reference = original["condition_anchor"] if name == "anchor" else original["gate2"][name]
    matched(dict(arm=saved["metrics"], reference=reference))
    model = scratch(
        "BACA" if name == "anchor" else name, gain=0.125, design=Architecture(condition_anchor=name == "anchor")
    )
    model.load_state_dict(saved["weights"], strict=True)
    if saved["calibration"]:
        model.calibration = Calibration(**saved["calibration"])
    return model.requires_grad_(False).eval(), saved["metrics"]["curve"][-1]["loss"]


def pairs(split):
    """Each independent twin reuses its sibling's scope seed, never its bank or history."""
    if split not in ("train", "development"):
        raise ValueError("Only synthetic probe domains")
    for d, domain in enumerate(DOMAINS[split]):
        for j, (left, right, other) in enumerate(permutations(COLORS, 3)):
            template = trial(2, 6 * (24 * d + j + 1000) + 4, split)
            a, b = template.panel, template.history[-1].panel
            noun = domain.noun
            scope = Scope(f"probe/{split}/{d}/{j}", split, session="fixed" if split == "development" else "")
            filler = [Reading(a, "valve", other, True)] * 9
            filler += [Reading(b, "valve", other, False)] * 3 + [Reading(b, "valve", left, True)]
            filler += [Reading(b, noun, (left, right)[i % 2], i % 2 == 0) for i in range(19)]
            lag = 16 + (j + d) % 4
            for correct in (left, right):
                opening = [Reading(a, noun, button, button == correct) for button in (left, right)]
                example = Trial(scope, "renewal", tuple(opening + filler[:lag]), a, noun, (left, right), correct)
                yield example, opening + filler


def trajectory_states(model, tok, split):
    """Use the actual cell and Bank. Memoize identical immutable observation features only."""
    cell = model.cell

    @lru_cache(None)
    def feature(reading):
        ids, event = reading.encode(tok, "observation")
        ids = torch.tensor(ids, device=cell.P.weight.device)
        cue = tuple(i for i in ids[: event.cue_end].tolist() if i >= 16)
        key = cue_key(model, cue) if model.arm == "BACA" else None
        raw = model.forward_prelude_hidden(ids[None])[0].float()
        return Evidence(event, pool(cell, raw[ids >= 16], key), cue, key)

    states = {lag: [] for lag in LAGS}
    examples, hard = [], []
    ambiguous = restored = split_count = counts_correct = 0
    for e, history in pairs(split):
        examples.append(e)
        bank = Bank(e.scope, calibration=model.calibration)
        h = cell.P.weight.new_zeros(32)
        first, second = map(feature, history[:2])
        for j, reading in enumerate(history):
            item = feature(reading)
            if model.arm == "BACA":
                bank.observe(cell, replace(item, event=replace(item.event, uid=str(j))))
            else:
                h = cell(item.x, h).h
            if j == 1:
                original = bank.active
            lag = j - 1
            returning = j + 1 == len(e.history)
            if lag not in LAGS and not returning:
                continue
            if model.arm == "BACA":
                selected, h = bank.read(first.key, soft=model.design.soft_read)
                if returning:
                    ambiguous += int(bank.match(first.key)[1])
                    split_count += int(bank.active != original)
                    restored += int(selected == original and bank.active != original)
                    slot = bank.slots[original]
                    hard.append(slot.h)
                    # Explicit count tables control the comparison only. Never feed them to the reader.
                    wins = [slot.counts[o.event.key].s for o in (first, second)]
                    counts_correct += int(wins == [int(e.correct == c) for c in e.options])
            if lag in states:
                states[lag].append(h)
            if returning:
                states["return"].append(h)
    routing = None
    if hard:
        routing = dict(
            switched=split_count,
            ambiguous=ambiguous,
            restored=restored,
            original_counts_correct=counts_correct,
            original_unchanged=torch.equal(torch.stack(hard), torch.stack(states[9])),
        )
    return examples, {lag: torch.stack(v) for lag, v in states.items()}, routing


def ridge(x, y, z, classes, *, quadratic=False):
    """Fixed ridge penalty, fit scaling and weights on the probe training partition alone."""
    x, z = x.double(), z.double()
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-10)
    x, z = (x - mu) / sd, (z - mu) / sd
    if quadratic:
        i, j = torch.triu_indices(x.size(1), x.size(1))
        x = torch.cat((x, x[:, i] * x[:, j]), dim=1)
        z = torch.cat((z, z[:, i] * z[:, j]), dim=1)
    gram = x @ x.T
    labels = F.one_hot(y, classes).double()
    return (z @ x.T) @ torch.linalg.solve(gram + torch.eye(len(x)), labels)


def accuracy(logits, y):
    return float((logits.argmax(1) == y).double().mean())


def decode(x, z, train, test):
    """Separate knowledge of which press succeeded from knowledge of its color."""

    def labels(rows):
        targets = torch.tensor([COLORS.index(e.correct) for e in rows])
        options = torch.tensor([[COLORS.index(c) for c in e.options] for e in rows])
        return targets, options, (targets == options[:, 1]).long()

    y, buttons, position = labels(train)
    truth, candidates, index = labels(test)
    linear = ridge(x, y, z, 4)
    first = ridge(x, buttons[:, 0], z, 4)
    second = ridge(x, buttons[:, 1], z, 4)
    order = ridge(x, position, z, 2)
    composed = torch.where(order[:, :1] > order[:, 1:], first, second)
    return dict(
        color=accuracy(linear, truth),
        conditional=accuracy(linear.gather(1, candidates), index),
        quadratic_color=accuracy(ridge(x, y, z, 4, quadratic=True), truth),
        first_color=accuracy(first, candidates[:, 0]),
        second_color=accuracy(second, candidates[:, 1]),
        success_position=accuracy(order, index),
        composed_color=accuracy(composed, truth),
    )


def rms(x):
    return x.double().square().mean().sqrt().item()


def difference(x):
    return x[::2] - x[1::2]


def retention(model, train, test):
    examples, xs, _ = train
    held, zs, _ = test
    curve = {}
    for lag in LAGS:
        h = zs[lag]
        delta = model.cell.residual(h)
        curve[str(lag)] = dict(
            **decode(xs[lag], h, examples, held),
            h_rms=rms(h),
            rule_h_rms=rms(difference(h)),
            residual_rms=rms(delta),
            rule_residual_rms=rms(difference(delta)),
        )
    return curve


def token(tok, color):
    ids = tok.encode(" " + color)
    if len(ids) != 1:
        raise ValueError("First-token margin requires single-token buttons")
    return ids[0]


def prefill(model, tok, examples, states=None, *, reset=False, goal_only=False):
    """Unrounded first-button margins, without constraining the generated distribution."""
    view = copy(model)
    device = model.embedder.logit_gain.device
    sequences = [torch.tensor([*tok.encode(e.prompt(reset=reset)), *tok.reg_ids]) for e in examples]
    batch = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=tok.pad_id).to(device)
    end = torch.tensor([len(x) - 1 for x in sequences], device=device)
    rows = torch.arange(len(examples), device=device)
    if states is not None:
        view.frozen_h = states.to(device)[:, None]
        if goal_only:
            starts = torch.tensor([len(tok.encode(e.context())) for e in examples], device=device)
            mask = torch.arange(batch.size(1), device=device)[None] >= starts[:, None]
            view.frozen_h = view.frozen_h * mask[..., None]
    hidden = view.forward_hidden(batch, num_loops=LOOPS)[0][rows, end]
    logits = view.embedder.project_logits(hidden).float().cpu()
    return logits


def summarize_logits(logits, baseline, candidates):
    selected = logits.gather(1, candidates)
    margin = selected[:, 0] - selected[:, 1]
    correct = torch.arange(len(margin)) % 2
    effect = difference(margin)
    shift = logits - baseline
    return dict(
        top1=accuracy(logits, candidates[torch.arange(len(logits)), correct]),
        ranked=accuracy(selected, correct),
        mean_abs_margin=float(margin.abs().mean()),
        mean_abs_change=float(effect.abs().mean()),
        mean_aligned_change=float(effect.mean()),
        aligned_pairs=int((effect > 0).sum()),
        ranked_flips=int((margin[::2] * margin[1::2] < 0).sum()),
        top1_flips=int((difference(logits.argmax(1)) != 0).sum()),
        vs_zero_top1_changes=int((logits.argmax(1) != baseline.argmax(1)).sum()),
        vs_zero_logit_rms=rms(shift),
        rule_logit_rms=rms(difference(logits)),
    )


def interventions(model, tok, held, states):
    device = model.embedder.logit_gain.device
    candidates = torch.tensor([[token(tok, c) for c in e.options] for e in held])
    names = {"zero": None}
    if states:
        names.update(
            returned=states["return"],
            before_valves=states[0],
            before_split=states[9],
            goal_only=states["return"],
            cue_only=states["return"],
            cue_zero=None,
        )
    visible = [replace(e, history=e.history[:2]) for e in held]
    names["visible"] = None
    scores = {k: [] for k in names}
    core = []
    for start in range(0, len(held), 16):
        sl = slice(start, start + 16)
        for name, values in names.items():
            examples = visible[sl] if name == "visible" else held[sl]
            scores[name].append(
                prefill(
                    model,
                    tok,
                    examples,
                    None if values is None else values[sl],
                    reset=name.startswith("cue"),
                    goal_only=name == "goal_only",
                )
            )
        # Native first-loop input before residual addition, at the answer boundary.
        seqs = [torch.tensor([*tok.encode(e.prompt()), *tok.reg_ids]) for e in held[sl]]
        ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=tok.pad_id).to(device)
        pre = model.forward_prelude_hidden(ids)
        x = model.loop_norm(pre) + model.loop_embedding[0]
        core.append(x[torch.arange(len(seqs)), [len(s) - 1 for s in seqs]].cpu())
    scores = {k: torch.cat(v) for k, v in scores.items()}
    out = {
        k: summarize_logits(v, scores["cue_zero" if k == "cue_only" else "zero"], candidates)
        for k, v in scores.items()
        if k not in ("visible", "cue_zero")
    }
    truth = candidates[torch.arange(len(held)), torch.arange(len(held)) % 2]
    out["visible_no_state_top1"] = accuracy(scores["visible"], truth)
    out["core_input_rms"] = rms(torch.cat(core))
    return out


def goal_cost(model, tok, held, states):
    """NTP loss in the region trained with a state. Reveal the button only after it is scored."""
    device = model.embedder.logit_gain.device
    measurements = {}
    for name, values in states.items():
        parts = []
        for i in range(0, len(held), 16):
            examples = held[i : i + 16]
            sequences, spans, targets = [], [], []
            for j, e in enumerate(examples):
                prompt = tok.encode(e.prompt())
                start = len(tok.encode(e.context()))
                lead = len(tok.encode(e.prompt().rsplit(" to light", 1)[0]))
                if prompt[lead] != token(tok, "to"):
                    raise ValueError("Unexpected action phrase")
                answer = token(tok, e.correct)
                seq = [*prompt, *tok.reg_ids, answer, tok.token_to_id("\n")]
                sequences.append(torch.tensor(seq[:-1]))
                # Whole goal excluding registers, then the button and delimiter.
                plain = len(tok.encode(e.context().rsplit(" I press ", 1)[0]))
                spans.append((j, plain - 1))
                targets.append((token(tok, "to"), 0, 0, 0, 1))
                for t in [*range(start + 1, len(prompt)), len(seq) - 2, len(seq) - 1]:
                    spans.append((j, t - 1))
                    targets.append((seq[t], int(t == lead), int(t == len(seq) - 2), int(t < len(prompt)), 0))
            ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=tok.pad_id).to(device)
            view = copy(model)
            if values is not None:
                begins = torch.tensor([len(tok.encode(e.context())) for e in examples], device=device)
                mask = torch.arange(ids.size(1), device=device)[None] >= begins[:, None]
                h = values[i : i + 16]
                view.frozen_h = h.to(device)[:, None]
                if name != "throughout":
                    view.frozen_h = view.frozen_h * mask[..., None]
            hidden = view.forward_hidden(ids, num_loops=LOOPS)[0]
            row, t = torch.tensor(spans, device=device).T
            logits = model.embedder.project_logits(hidden[row, t]).float()
            labels = torch.tensor(targets)
            costs = F.cross_entropy(logits, labels[:, 0].to(device), reduction="none").cpu()
            parts.append(torch.stack([costs, *labels[:, 1:].T], dim=1))
        costs, lead, answer, prompt, plain = torch.cat(parts).T
        measurements[name] = dict(
            goal_nll=float(costs[prompt.bool()].mean()),
            goal_to_prob=float((-costs[lead.bool()]).exp().mean()),
            plain_to_prob=float((-costs[plain.bool()]).exp().mean()),
            to_nll=float(costs[lead.bool()].mean()),
            button_nll=float(costs[answer.bool()].mean()),
        )
    return measurements


def writing(model, tok):
    """Inspect the first update to zero state for matched on/off observations."""
    cell = model.cell
    features, steps = [], []
    for e, _ in pairs("development"):
        bank = Bank(e.scope)
        r = e.history[0]
        ids, event = r.encode(tok, "one")
        ids = torch.tensor(ids)
        cue = tuple(i for i in ids[: event.cue_end].tolist() if i >= 16)
        key = cue_key(model, cue) if model.arm == "BACA" else None
        raw = model.forward_prelude_hidden(ids[None])[0].float()
        x = pool(cell, raw[ids >= 16], key)
        features.append(x)
        code = CODES[bank.order[0]] if model.arm == "BACA" else None
        steps.append(cell(x, x.new_zeros(32), code=code))
    x = torch.stack(features)
    u = cell.P(x)
    c = torch.stack([s.candidate for s in steps])
    h = torch.stack([s.h for s in steps])
    return dict(
        candidate_abs_above_099=float((c.tanh().abs() > 0.99).float().mean()),
        state_input_rms=rms(u),
        pooled_relative_change=rms(difference(x)) / rms(x),
        projected_relative_change=rms(difference(u)) / rms(u),
        state_relative_change=rms(difference(h)) / rms(h),
        rate_clipped=float(torch.stack([s.saturated for s in steps]).float().mean()) if cell.arm == "BACA" else None,
    )


def reversal_swaps(model, tok):
    """Repeat the original two-state test with the actual generation and newline ranking paths."""
    results = []
    with MemoryManager(tok) as manager:
        for i in range(16):
            e = trial(2, 6 * (i // 2) + 2 + i % 2, "development")
            states = (None, None)
            if model.cell:
                session = Session(model, tok, e.scope)
                for j, r in enumerate(e.history):
                    if j and r.panel != e.history[j - 1].panel:
                        slot, before = session.bank.active, session.bank.current.h
                    session._advance(session.bank, Record(e.scope, str(j), "log", 1, r))
                if model.arm == "BACA":
                    if slot == session.bank.active or session.bank.probe:
                        raise ValueError("Missing confirmed reversal")
                    before = session.bank.slots[slot].h
                states = (before, session.bank.current.h)
            guesses, margins = [], []
            for h in states:
                view = copy(model)
                view.frozen_h = h
                response = ask(Session(view, tok, e.scope), manager, e, reset=True)
                guesses.append(classify(response["free"], e.options, e.correct))
                yes = e.options.index(e.correct)
                margins.append(response["scores"][yes] - response["scores"][1 - yes])
            results.append((guesses, margins))
    return dict(
        trials=len(results),
        valid_replies=sum(2 - g.count("invalid") for g, _ in results),
        valid_pairs=sum("invalid" not in g for g, _ in results),
        free_flips=sum(set(g) == {"correct", "wrong_choice"} for g, _ in results),
        ranked_flips=sum(a * b < 0 for _, (a, b) in results),
        mean_abs_change=sum(abs(b - a) for _, (a, b) in results) / len(results),
        mean_aligned_change=sum(b - a for _, (a, b) in results) / len(results),
    )


@torch.no_grad()
def diagnose(model, tok, device):
    before = _fingerprint(model)
    result = dict(fingerprint=before, parameters=model.counts()["inference_total"])
    costs = {"zero": None}
    if model.cell:
        result["first_write"] = writing(model, tok)
        initial = scratch(model.arm, gain=0.125, design=model.design)
        result["scratch_first_write"] = writing(initial, tok)
        train = trajectory_states(model, tok, "train")
        test = trajectory_states(model, tok, "development")
        held, states, result["routing"] = test
        result["retention"] = retention(model, train, test)
        returned = states["return"]
        costs.update(
            actual=returned,
            constant=train[1]["return"].mean(0).expand_as(returned),
            throughout=train[1]["return"].mean(0).expand_as(returned),
            opposite=returned.view(-1, 2, 32).flip(1).reshape_as(returned),
        )
        delta = model.cell.residual(returned)
        result["common_energy_fraction"] = (rms(delta.mean(0)) / rms(delta)) ** 2
    else:
        held = [e for e, _ in pairs("development")]
        states = {}
    model.to(device)
    result["pairs"] = len(held) // 2
    result["goal_cost"] = goal_cost(model, tok, held, costs)
    result["interventions"] = interventions(model, tok, held, states)
    result["reversal_swaps"] = reversal_swaps(model, tok)
    if _fingerprint(model.cpu()) != before:
        raise ValueError("Model parameters changed during diagnostics")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer")
    p.add_argument("directory", type=Path)
    p.add_argument("--replay", action="store_true", help="Run the prior fixed pilot into a fresh local directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    if sha(args.tokenizer) != TOKENIZER:
        p.error("Expected V8K")
    tokenizer = DevelopmentalTokenizer.load(args.tokenizer)
    if args.replay:
        replay(tokenizer, args.device, args.directory)
    report = {}
    for name in (args.arm,) if args.arm else ARMS:
        m, loss = load_arm(args.directory, name)
        report[name] = dict(last_loss=loss, **diagnose(m, tokenizer, args.device))
    print(json.dumps(report, indent=2, allow_nan=False))
