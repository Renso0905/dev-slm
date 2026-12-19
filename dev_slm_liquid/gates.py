"""Development-only fixed screens. All updates are disposable, with no checkpoint I/O."""

import argparse
import json
from copy import copy
from statistics import mean

import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.memory.library import MemoryManager
from dev_slm.tokenizer import DevelopmentalTokenizer

from .architecture import Architecture
from .curriculum import LOOPS, fit, trial, window_state
from .experiment import classify
from .session import Record, Session


def score(replies):
    counts = {k: replies.count(k) for k in ("correct", "wrong_choice", "invalid")}
    return dict(counts=counts, valid=1 - counts["invalid"] / len(replies), accuracy=counts["correct"] / len(replies))


def acquired(result):
    return result["valid"] > 0.95 and result["accuracy"] > 0.90


def ask(session, manager, example, *, reset=False):
    return session.answer(
        example.scope,
        manager,
        example.prompt(reset=reset),
        options=example.options,
        cue=example.panel,
        max_ids=4,
        causal=True,
    )


@torch.no_grad()
def screen(model, tok, gate, count):
    results = {}
    with MemoryManager(tok) as manager:
        for i in range(count):
            e = trial(gate, i, "development")
            session = Session(model, tok, e.scope, loops=LOOPS)
            if model.cell:
                for j, r in enumerate(e.history):
                    session.observe(Record(e.scope, str(j), "log", 1, r))
            response = ask(session, manager, e)
            kind = classify(response["free"], e.options, e.correct)
            scores = response["scores"]
            ranked = e.options[int(scores[1] > scores[0])] == e.correct
            results.setdefault(e.scene, []).append((kind, ranked))
    return {k: dict(**score([v[0] for v in rows]), ranked=mean(v[1] for v in rows)) for k, rows in results.items()}


@torch.no_grad()
def state_check(model, tok, count):
    """On actual reversals compare A and B without changing the prompt or scoring pool."""
    flips = aligned = missing = 0
    max_error = 0.0
    with MemoryManager(tok) as manager:
        for i in range(count):
            e = trial(2, 6 * (i // 2) + 2 + i % 2, "development")
            s = Session(model, tok, e.scope)
            seen = []

            def observe_features(cell, args):
                seen.append(args[0].reshape(-1, 256))

            hook = model.cell.register_forward_pre_hook(observe_features)
            try:
                window_state(model, tok, e)
                packed = torch.cat(seen)
                seen.clear()
                # BLC has one recurrent state. Snapshot it at the A/B boundary.
                switch = next(j for j, r in enumerate(e.history) if r.panel == e.panel)
                for j, r in enumerate(e.history):
                    if j == switch:
                        a_slot, before = s.bank.active, s.bank.current.h
                    s.observe(Record(e.scope, str(j), "log", 1, r))
                live = torch.cat(seen)
            finally:
                hook.remove()
            max_error = max(max_error, float((packed - live).abs().max()))
            if model.arm == "BACA":
                if a_slot == s.bank.active or a_slot not in s.bank.slots or s.bank.probe:
                    missing += 1
                    continue
                before = s.bank.slots[a_slot].h
            guesses = []
            for h in (before, s.bank.current.h):
                view = copy(model)
                view.frozen_h = h.detach()
                clean = Session(view, tok, e.scope)
                response = ask(clean, manager, e, reset=True)
                guesses.append(classify(response["free"], e.options, e.correct))
            flips += set(guesses) == {"wrong_choice", "correct"}
            aligned += guesses == ["wrong_choice", "correct"]
    return dict(
        trials=count,
        missing=missing,
        flips=flips,
        aligned=aligned,
        flip_rate=flips / count,
        max_feature_error=max_error,
        passed=flips / count > 0.8 and max_error <= 1e-4,
    )


def matched(runs):
    if len({(r["stream"], r["positions"], r["ntp_targets"]) for r in runs.values()}) != 1:
        raise ValueError("Unmatched training budget or sequence")


def switch_pattern(runs):
    """Necessary directions on free responses. One seed cannot establish reliable separation."""
    u, blc, baca = (runs[a] for a in ("U", "BLC", "BACA"))
    control = u["renewal"]["accuracy"]
    return dict(
        u_at_chance=0.45 <= control <= 0.55,
        blc_above_u=blc["renewal"]["accuracy"] > control,
        baca_above_u=baca["renewal"]["accuracy"] > control,
        baca_above_blc_noise=baca["noise"]["accuracy"] > blc["noise"]["accuracy"],
        baca_above_blc_renewal=baca["renewal"]["accuracy"] > blc["renewal"]["accuracy"],
    )


def run(tok, device, steps=320, switch_steps=48, count=48):
    if steps < 1 or switch_steps < 1 or count < 24 or count % 24:
        raise ValueError("Expected complete domain and scenario pairs")
    visible = {}
    report = dict(seed=1701, loops=LOOPS, gain=0.125, layout="causal_ntp", gate1=visible)
    backbone = None
    for rotate in (False, True):
        model, metrics = fit(tok, "U", rotate, device, steps, 16)
        result = screen(model, tok, 1, 64)["visible"]
        visible[str(rotate)] = dict(**metrics, **result, passed=acquired(result))
        if acquired(result) and (backbone is None or result["accuracy"] > visible["False"]["accuracy"]):
            backbone = model
    matched(visible)
    if backbone is None:
        return report
    rotate = backbone.cfg.tier.endswith("-ROT")
    switches, checks = {}, {}
    report.update(rotate=rotate, gate2=switches, gate3=checks)
    for arm in ("U", "BLC", "BACA"):
        model, metrics = fit(tok, arm, rotate, device, switch_steps, 6, backbone=backbone)
        switches[arm] = dict(**metrics, **screen(model, tok, 2, count))
        if model.cell:
            checks[arm] = state_check(model, tok, count // 3)
    matched(switches)
    report["gate2_directions"] = switch_pattern(switches)
    # Only one planned follow-up, after observing the default learning curve.
    if (
        checks["BACA"]["flip_rate"] <= 0.8
        and switches["BACA"]["curve"][-1]["loss"] < switches["BACA"]["curve"][0]["loss"]
    ):
        model, metrics = fit(
            tok, "BACA", rotate, device, switch_steps, 6, backbone=backbone, design=Architecture(condition_anchor=True)
        )
        matched(dict(**switches, anchor=metrics))
        report["condition_anchor"] = dict(
            **metrics, **screen(model, tok, 2, count), state=state_check(model, tok, count // 3)
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer")
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--switch-steps", type=int, default=48)
    p.add_argument("--count", type=int, default=48)
    args = p.parse_args()
    if sha(args.tokenizer) != TOKENIZER:
        p.error("Expected V8K")
    tok = DevelopmentalTokenizer.load(args.tokenizer)
    print(json.dumps(run(tok, args.device, args.steps, args.switch_steps, args.count), indent=2, allow_nan=False))
