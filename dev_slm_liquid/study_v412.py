"""From-scratch matched teaching streams for #60. No derived answers are trained."""

import argparse
from copy import copy
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from random import Random

import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.data.worlds import DOMAINS
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm.train.development import digest, seed
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

from .binding import V41, V412, V413, V414, V415, V416, V417
from .buttons_v41 import question
from .contexts import CODES, Bank, visible_subject
from .curriculum import Trial
from .model import scratch
from .scan import evidence
from .stream import Reading, observations
from .supplied import COLORS, ITEMS, LOOPS, PEOPLE, TOKENIZER, Example, load, target
from .supplied import loss as fact_loss

OUTPUT_ARMS = {"v417": "v412"}
SELECT_ARMS = {f"v416{x}": "v412" for x in "abc"}
WALK_ARMS = {"v415": "v412", "unaligned415": "v412"}
PROTECTED_ARMS = {"v414": "v412", "mixed414": "mixed16"}
FACTOR_ARMS = {"v413": "v412", "mixed413": "mixed16"}
BASE = V412(compound="sum", routing="none", controlled=False)
ARMS = {
    "simple": V41(),
    "matched": V41(),
    "v412": V412(),
    "product": replace(BASE, compound="product"),
    "hybrid": replace(BASE, compound="hybrid"),
    "drive": replace(BASE, controlled=True),
    "router": replace(BASE, routing="query"),
    "capacity": replace(BASE, routing="record"),
    "fixed": replace(BASE, fixed_gate=True),
    "geometry": BASE,
    "action_geometry": V41(addressing="action"),
    "simple412": V412(),
}
SIMPLE = ("simple", "simple412")
PROBES = {
    "mixed4": V412(),
    "wide": V412(),
    "mixed16": V412(),
    "mul16": V412(compound="product"),
    "add16": V412(compound="normalized"),
}
SHORT = ("kite", "lamp", "drum", "fan", "cart", "cup", "desk", "spoon", "coin", "brush", "crown", "phone")
LONG = ("wagon", "piano", "bowl", "tripod")
MAIN = ("simple", "matched", "v412", "simple412")
SEEDS = (1701, 1702, 1703)
BUTTONS = ("red", "blue")
SIZE = 8


def buttons(index, simple):
    # One balanced block. Both curricula query the same devices with the same targets.
    rng = Random(seed("joint-devices", index))
    a, b = rng.sample([d.noun for d in DOMAINS["train"]], 2)
    panel = observations(index)[0]
    order = rng.sample(BUTTONS, 2)
    scope = Scope(f"v412/buttons/{index}", "train")
    rows = []
    for x, y in product(BUTTONS, repeat=2):
        for device, winner in ((a, x), (b, y)):
            pairs = ((device, winner),) * 2 if simple else ((a, x), (b, y))
            history = tuple(Reading(panel, n, c, c == w) for n, w in pairs for c in order)
            rows.append(Trial(scope, "short", history, panel, device, BUTTONS, winner))
    return rows


def facts(index, simple):
    rows = []
    for j in range(SIZE):
        rng = Random(seed("joint-facts", index, j))
        who = rng.sample(PEOPLE, 4)
        items = rng.sample(ITEMS, 2)
        # Development always draws same-parity colors. Train on mixed pairs.
        colors = [rng.choice(COLORS[::2]), rng.choice(COLORS[1::2])]
        rng.shuffle(colors)
        links = []
        for k, verb in enumerate(("has", "saw")):
            for i in range(2):
                person = who[2 * k + i] if simple else who[i]
                links.append((f"The {person} {verb} the", items[i ^ k]))
        links.extend((f"The {noun} is", color) for noun, color in zip(items, colors, strict=True))
        prompt, answer = links[4 + j % 2 if index % 2 else j % 4]
        rng.shuffle(links)
        records = tuple(f"{p} {w}." for p, w in links)
        rows.append(Example(Scope(f"v412/facts/{index}/{j}", "train"), records, prompt, answer))
    return rows


def probe_rows(arm, index, kind):
    """Same slot lengths, queries and labels. Randomize identities without replacement."""
    if arm not in PROBES or kind not in ("buttons", "facts") or not 0 <= index < 200:
        raise ValueError("Invalid probe stream")
    if kind == "buttons":
        rows = buttons(index, False)
        if arm == "mixed4":
            return rows
        rng = Random(seed("device-pool", index))
        small = iter(rng.sample(SHORT, 2))
        names = {r.device: rng.choice(LONG) if r.device == "wagon" else next(small) for r in rows[:2]}
        history = {}
        for e in rows:
            history[e.history] = tuple(replace(r, device=names[r.device]) for r in e.history)
        return [replace(e, history=history[e.history], device=names[e.device]) for e in rows]
    rows = facts(index, False)
    if arm == "wide":
        return rows
    # One, two, two, then three competing rows per quartet. Rotate the slots.
    count = (1, 2, 2, 3)[index // 50]
    plain = facts(index, True)
    return [r if (j + index // 2 + j // 4 * 2) % 4 < count else plain[j] for j, r in enumerate(rows)]


def button_step(model, tok, rows, goal, penalty):
    if any(
        e.scope.split != "train"
        or e.scope.session
        or len(e.history) != 4
        or any(r.panel != e.panel for r in e.history)
        or {r.button for r in e.history if r.device == e.device and r.lit} != {e.correct}
        for e in rows
    ):
        raise ValueError("Only same-panel observed training demonstrations")
    cell = model.cell
    device = cell.P.weight.device
    # Reuse exactly identical visible observations within this batch. States remain independent.
    unique = dict.fromkeys(r for e in rows for r in e.history)
    encoded = [r.encode(tok, "reading") for r in unique]
    chunks = [torch.tensor(ids) for ids, _ in encoded]
    raw = model.forward_prelude_hidden(pad_sequence(chunks, batch_first=True, padding_value=tok.pad_id).to(device))
    for r, (ids, event), features in zip(unique, encoded, raw, strict=True):
        cue = tuple(i for i in ids[: event.cue_end] if i >= 16)
        key = torch.nn.functional.normalize(cell.P(features[: len(cue)].mean(0).float()), dim=-1)
        visible = [i for i, v in enumerate(ids) if v >= 16]
        unique[r] = (evidence(cell, event, features[visible], cue, key), len(ids))
    codes = torch.stack([CODES[Bank(e.scope).order[0]] for e in rows]).to(device)
    h = cell.initial_state().expand(len(rows), -1, -1)
    # The matched stream has two devices, one panel, and no context splits.
    # Gather by the words in the visible prompt before constructing any targets.
    histories = [e.history for e in rows]
    if isinstance(model.design, V414):
        histories = []
        for row in rows:
            subject = visible_subject(question(row, goal), (r.device for r in row.history))
            history = tuple(r for r in row.history if r.device == subject)
            if len(history) != 2 or model.design.subject_capacity < 2:
                raise ValueError("Expected two observations of one unambiguous visible subject")
            histories.append(history)
    addresses = []
    for j in range(len(histories[0])):
        items = [unique[history[j]][0] for history in histories]
        keys = torch.stack([r.address for r in items])
        addresses.append(keys)
        h = cell(torch.stack([r.x for r in items]), h, address=keys, code=codes).h
    model_view = copy(model)
    model_view.frozen_h = h[:, None]
    ids, labels = [], []
    for e in rows:
        q = [*tok.encode(question(e, goal)), *tok.reg_ids]
        word, stop = target(tok, e.correct)
        ids.append(torch.tensor([*q, word]))
        labels.append(torch.tensor([-100] * (len(q) - 1) + [word, stop]))
    x = pad_sequence(ids, batch_first=True, padding_value=tok.pad_id).to(device)
    y = pad_sequence(labels, batch_first=True, padding_value=-100).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        nll, _ = model_view.compute_loss(x, y, num_loops=LOOPS, checkpoint_loops=False)
    loss = nll
    if penalty:
        if any(len({(r.device, r.button) for r in e.history}) != 4 for e in rows):
            raise ValueError("Only distinct addresses are eligible")
        k = torch.stack(addresses, 1)
        gram = k @ k.transpose(-2, -1)
        loss = loss + 0.05 * gram.triu(1).square().sum() / (len(rows) * 6)
    count = sum(unique[r][1] for e in rows for r in e.history)
    return loss, nll.detach(), sum(map(len, ids)), count


def fresh(arm, s):
    if arm in OUTPUT_ARMS:
        design = V417()
    elif arm in SELECT_ARMS:
        design = V416(readout=arm[-1].upper())
    elif arm in WALK_ARMS:
        design = V415(aligned=arm == "v415")
    elif arm in PROTECTED_ARMS:
        design = V414()
    elif arm in FACTOR_ARMS:
        design = V413()
    else:
        design = PROBES[arm] if arm in PROBES else ARMS[arm]
    model = scratch("BACA", seed=s, gain=0.125, design=design)
    weights = sum(p.numel() for p in model.parameters())
    ids = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    if (
        weights != model.counts()["inference_total"]
        or weights >= (2_500_000 if isinstance(design, V413) else 2_000_000)
        or len(ids) != len(set(ids))
        or set(ids) != {id(p) for p in model.parameters()}
    ):
        raise ValueError("Weight budget or optimizer coverage mismatch")
    return model


def validate_facts(batch):
    if any(e.scope.split != "train" or e.scope.session or f"{e.prompt} {e.answer}." not in e.records for e in batch):
        raise ValueError("Target must be a directly observed record completion")


def restore(path, device="cpu"):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    s = obj["stats"]
    model = fresh(s["arm"], s["seed"])
    model.load_state_dict(obj["weights"], strict=True)
    if (
        s["design"] != asdict(model.design)
        or s["tokenizer"] != TOKENIZER
        or s["loops"] != LOOPS
        or s["parameters"] != model.counts()["inference_total"]
        or _fingerprint(model) != s["fingerprint"]
    ):
        raise ValueError("Snapshot mismatch")
    return model.to(device).eval(), s


def train(tok, out, arm, s, steps, device):
    stream_arm = (FACTOR_ARMS | PROTECTED_ARMS | WALK_ARMS | SELECT_ARMS | OUTPUT_ARMS).get(arm, arm)
    if (arm != stream_arm or arm in PROBES) and steps != 400:
        raise ValueError("The matched probe requires 400 updates")
    path = out / str(s) / (arm + ".pt")
    if path.exists() or steps < 4 or steps % 4:
        raise ValueError("Fresh path and complete four-update cycles required")
    path.parent.mkdir(exist_ok=True, parents=True)
    model = fresh(arm, s)
    base = fresh("matched", s).state_dict()
    shared = model.state_dict()
    if any(not torch.equal(v, shared[k]) for k, v in base.items() if k in shared):
        raise ValueError("Initialization mismatch")
    del base, shared
    print("start", arm, s, model.counts()["train_total"], flush=True)
    model.to(device).train()
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1, new_branch=model.cell)
    schedule = WSDSchedule(steps, max(1, steps // 20), steps // 5)
    simple = arm in SIMPLE
    stream = ""
    counts = {k: [0, 0, 0] for k in ("buttons", "facts")}
    recent = {"buttons": [], "facts": []}
    for step in range(steps):
        index = step // 2
        opt.zero_grad()
        opt.set_lr_multiplier(schedule.lr_multiplier(step))
        if step % 2:
            kind = "facts"
            rows = probe_rows(stream_arm, index, kind) if stream_arm in PROBES else facts(index, simple)
            validate_facts(rows)
            loss, tokens, observed = fact_loss(model, tok, rows)
            nll = loss.detach()
        else:
            kind = "buttons"
            rows = probe_rows(stream_arm, index, kind) if stream_arm in PROBES else buttons(index, simple)
            loss, nll, tokens, observed = button_step(
                model, tok, rows, bool(index % 2), arm in ("geometry", "action_geometry")
            )
        stream = digest([stream, step, kind, repr(rows)])
        counts[kind][0] += tokens
        counts[kind][1] += observed
        counts[kind][2] += 2 * len(rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        recent[kind].append(float(nll))
        if (step + 1) % 100 == 0 or step + 1 == steps:
            means = {k: sum(v[-50:]) / len(v[-50:]) for k, v in recent.items()}
            print(s, arm, step + 1, means, flush=True)
    stats = dict(
        design=asdict(model.design),
        arm=arm,
        seed=s,
        steps=steps,
        size=SIZE,
        loops=LOOPS,
        tokenizer=TOKENIZER,
        stream=stream,
        counts=counts,
        parameters=model.counts()["inference_total"],
        final_nll=means,
        fingerprint=_fingerprint(model),
    )
    with path.open("xb") as f:
        torch.save(dict(stats=stats, weights=model.state_dict()), f)
    _, verified = restore(path)
    if verified != stats:
        raise ValueError("Snapshot verification failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    choices = ARMS | PROBES | FACTOR_ARMS | PROTECTED_ARMS | WALK_ARMS | SELECT_ARMS | OUTPUT_ARMS
    p.add_argument("--arms", choices=choices, nargs="+", default=MAIN)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    tok = load(args.tokenizer)
    for s in args.seeds:
        for arm in args.arms:
            train(tok, args.output, arm, s, args.steps, args.device)
