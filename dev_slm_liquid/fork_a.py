"""Phase 1. Matched causal continuations for the existing Unified 2M arms."""

import argparse
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import Pilot, digest
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

from .architecture import DEFAULT, Architecture
from .curriculum import LOOPS, fit, trial, window_state
from .gates import acquired, screen
from .liquid import Calibration
from .model import scratch

STEPS = 160
DESIGNS = {
    "U": DEFAULT,
    "BLC": DEFAULT,
    "BACA": DEFAULT,
    "anchor": Architecture(condition_anchor=True),
    "mean": Architecture(cue_pool=False),
}
CHECKS = (0, 1, 20, 40, 80, 120, STEPS)


def lesson(step):
    """Two independent families per update. Each has opposite outcomes in fresh banks."""
    if not 0 <= step < STEPS:
        raise ValueError("Outside the fixed curriculum")
    rows = []
    for j in range(2):
        family = 2 * step + j
        gate = 1
        if j and step >= STEPS // 2:
            gate = 2
            # Equal cycles of noise, renewal, reversal, renewal. Vary the domain independently.
            cycle, phase = divmod(step - STEPS // 2, 4)
            family = 3 * (cycle + (STEPS // 8) * phase) + (0, 2, 1, 2)[phase]
        for flip in range(2):
            e = trial(gate, 2 * family + flip)
            # Slot code assignments must be identical between twins. Each scan starts empty.
            e = replace(e, scope=replace(e.scope, world=f"phase1/{step}/{j}"))
            rows.append(e)
    return rows


def prompt(e, *, visible, goal):
    if visible:
        observations = [r for r in e.history if r.panel == e.panel and r.device == e.device][:2]
    elif e.scene == "renewal":
        observations = e.history[-6:]
    else:
        observations = ()
    context = f"{e.panel} panel.\n" + "".join(r.text() for r in observations)
    stem = f"{context}{e.panel} panel. At the {e.device},"
    return stem, stem + (" to light the indicator" if goal else "") + " I press"


def continuation(tok, e, visible, goal):
    if e.scope.split != "train" or e.scope.session or e.scope.grants != ("public",):
        raise ValueError("Training requires independent public train histories")
    stem, text = prompt(e, visible=visible, goal=goal)
    prefix = tok.encode(stem)
    inputs = tok.encode(text)
    answer = tok.encode(f" {e.correct}\n")
    if inputs[: len(prefix)] != prefix or answer[-1] != tok.token_to_id("\n"):
        raise ValueError("Unstable prompt boundary or stop token")
    ids = torch.tensor([*inputs, *tok.reg_ids, *answer])
    labels = torch.full((len(ids), 4), -100)
    # Completed history and device are conditioning input. No loss (including MTP)
    # before the shared comma, and no prediction crossing the register boundary.
    for begin, end in ((len(prefix) - 1, len(inputs)), (len(inputs) + len(tok.reg_ids) - 1, len(ids))):
        for ahead in range(1, 5):
            if begin + ahead < end:
                labels[begin : end - ahead, ahead - 1] = ids[begin + ahead : end]
    return ids, labels


def batch_loss(model, tok, examples):
    # One differentiable read for each completed journal. The four suffixes
    # never enter the journal, even when an action happens to match a prior one.
    encoded = [continuation(tok, e, v, g) for e in examples for v in (False, True) for g in (False, True)]
    inputs, labels = zip(*encoded)
    device = model.embedder.logit_gain.device
    x = pad_sequence(inputs, batch_first=True, padding_value=tok.pad_id).to(device)
    y = pad_sequence(labels, batch_first=True, padding_value=-100).to(device)
    view = copy(model)
    if model.cell:
        h = torch.stack([window_state(model, tok, e) for e in examples])
        view.frozen_h = h.repeat_interleave(4, dim=0)[:, None]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        value, _ = view.compute_loss(
            x, y[:, :, 0], y[:, :, 1:].transpose(1, 2), num_loops=LOOPS, deep_supervision=True, checkpoint_loops=False
        )
    return value, sum(map(len, inputs)), int((y[:, :, 0] != -100).sum())


def build(name):
    arm = name if name in ("U", "BLC") else "BACA"
    return scratch(arm, gain=0.125, design=DESIGNS[name])


def prepare(tok, device, directory):
    directory.mkdir(parents=True, exist_ok=False)
    base, first = fit(tok, "U", False, device, 320, 16)
    result = screen(base, tok, 1, 64)["visible"]
    with (directory / "parent.pt").open("xb") as f:
        torch.save(dict(weights=base.state_dict(), first=first, visible=result), f)


def train(tok, device, directory, name):
    parent = torch.load(directory / "parent.pt", map_location="cpu", weights_only=True)
    if not acquired(parent["visible"]):
        raise ValueError("Parent failed visible choice")
    out = directory / name
    out.mkdir(exist_ok=False)
    model = build(name)
    branch = {k: v for k, v in model.state_dict().items() if k.startswith("cell.")}
    model.load_state_dict({**parent["weights"], **branch}, strict=True)
    model.to(device).train()
    plan = Pilot()
    opt = HybridMuonAdamW(model, lr=plan.lr, weight_decay=plan.decay, new_branch=model.cell)
    schedule = WSDSchedule(STEPS, STEPS // 20, STEPS // 5)
    stream, positions, targets = "", 0, 0

    def save(step, loss):
        metrics = dict(
            step=step,
            loss=loss,
            positions=positions,
            ntp_targets=targets,
            stream=stream,
            hidden_buttons=step * 8,
            parameters=model.counts()["inference_total"],
        )
        with (out / f"{step}.pt").open("xb") as f:
            torch.save(
                dict(
                    name=name,
                    design=asdict(model.design),
                    metrics=metrics,
                    weights=model.state_dict(),
                    fingerprint=_fingerprint(model),
                    calibration=asdict(model.calibration) if model.calibration else None,
                ),
                f,
            )
        print(name, metrics, flush=True)

    save(0, None)
    for step in range(STEPS):
        examples = lesson(step)
        stream = digest([stream, repr(examples)])
        opt.zero_grad()
        opt.set_lr_multiplier(schedule.lr_multiplier(step))
        products = []

        def collect(module, args, result):
            products.append(result.product.detach())

        hook = model.cell.register_forward_hook(collect) if model.arm == "BACA" else None
        try:
            value, tokens, scored = batch_loss(model, tok, examples)
        finally:
            if hook:
                hook.remove()
        if products:
            model.calibration = Calibration.fit(torch.stack(products))
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        positions += tokens
        targets += scored
        if step + 1 in CHECKS:
            save(step + 1, float(value.detach()))


def load(directory, name, step):
    state = torch.load(directory / name / f"{step}.pt", map_location="cpu", weights_only=True)
    model = build(name)
    model.load_state_dict(state["weights"], strict=True)
    if (
        state["name"] != name
        or state["metrics"]["step"] != step
        or state["design"] != asdict(model.design)
        or state["fingerprint"] != _fingerprint(model)
    ):
        raise ValueError("Unexpected Phase 1 snapshot")
    if state["calibration"]:
        model.calibration = Calibration(**state["calibration"])
    return model.requires_grad_(False).eval(), state["metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prepare", action="store_true", help="Create a fresh Gate 1 parent before training")
    parser.add_argument("--arms", nargs="+", choices=DESIGNS, default=["U", "BLC", "BACA", "anchor"])
    args = parser.parse_args()
    if sha(args.tokenizer) != TOKENIZER:
        parser.error("Expected the V8K tokenizer")
    tokenizer = DevelopmentalTokenizer.load(args.tokenizer)
    if args.prepare:
        prepare(tokenizer, args.device, args.directory)
    for name in args.arms:
        train(tokenizer, args.device, args.directory, name)
