"""Prepare the paired v6.3 upstream matcher experiment. This module never steps an optimizer."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule

from .balance_memory import Sessions
from .balance_probe import PRIMARY, extend
from .balance_report import LIVE
from .balance_train import stories
from .balance_train import streams as balanced
from .bundle_v49 import count
from .context_attention import Attentive, make
from .context_play import BATCH, STEPS, WIDTH, extended_stream
from .efficiency import vocabulary_loss
from .format_audit import verify
from .format_train import practice
from .interaction_eval import audit_rules
from .interaction_train import streams, verify_streams
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_train import LIMIT
from .v6_probe import battery_rows
from .v62_eval import confirmation_rows, matching_outcomes
from .v63_trace import distribution, entropy, masses, scalar
from .wheel_pool import Alternative
from .wheel_train import LR
from .wheels import LOOPS

PAIRS = {1701: (6301, 6302), 1702: (6303, 6304), 1703: (6305, 6306)}
ARMS = ("control", "optimizer", "temperature")
LENGTHS = dict(rehearsal=3 * STEPS, agreement=STEPS, formats=STEPS, balanced=STEPS)
TARGETS = sum(LENGTHS.values()) * BATCH * (WIDTH - 1)


def curriculum(tok, seed, text):
    interactions = streams(tok, seed)
    verify_streams(interactions)
    audit_rules(tok, interactions)
    formats = practice(tok, seed)
    verify(tok, formats)
    data = dict(
        rehearsal=extended_stream(tok, seed, review=True, shuffle=False),
        agreement=interactions["agreement"],
        formats=formats["mixed"],
        balanced=balanced(tok, seed, text)["balanced"],
    )
    audit_rules(tok, {"single": data["rehearsal"]})
    for stage, n in LENGTHS.items():
        require(data[stage].shape == (n, BATCH, WIDTH), "Wrong stage budget")
    require(
        torch.equal(data["balanced"][:, BATCH // 2 :], text[: STEPS // 2].reshape(STEPS, BATCH // 2, WIDTH)),
        "Unpaired stories",
    )
    return data


def build(parent, wheel, seed, arm):
    require(arm in ARMS and not parent.training, "Wrong matcher setup")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 332)
        core = Attentive(deepcopy(wheel), learn_temperature=arm == "temperature")
    path = Alternative(parent, core).eval()
    require(all(p.requires_grad == k.startswith("core.") for k, p in path.named_parameters()), "Training scope drift")
    return path


def optimizer(core, arm):
    require(arm in ARMS and hasattr(core, "temperature") == (arm == "temperature"), "Wrong optimizer arm")
    groups = []
    special = set()
    if arm == "optimizer":
        special = {core.match.weight, core.base.write.weight}
        groups.append(dict(params=[core.match.weight, core.base.write.weight], peak=2 * LR, weight_decay=0.0))
    elif arm == "temperature":
        special = {core.temperature}
        groups.append(dict(params=[core.temperature], peak=LR, weight_decay=0.0))
    groups.insert(0, dict(params=[p for p in core.parameters() if p not in special], peak=LR, weight_decay=0.01))
    opt = torch.optim.AdamW(groups, lr=LR, fused=True)
    if arm == "temperature":
        # Project after each update so a clipped temperature cannot get stuck below the floor.
        opt.register_step_post_hook(lambda *_: project_temperature(core))
    return opt


@torch.no_grad()
def project_temperature(core):
    core.temperature.clamp_(min=6)


def set_rates(opt, schedule, step):
    multiplier = schedule.lr_multiplier(step)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * multiplier


def monitor(tok):
    panels = battery_rows(tok)
    panels.update(confirmation_rows(tok, panels))
    extend(tok, panels, "monitor_", seed=630100, split="screen")
    rows = [panels["monitor_" + key] for key in PRIMARY]
    ids = torch.tensor([tok.encode(r.prompt) for panel in rows for r in panel])
    mask = torch.cat([matching_outcomes(panel) for panel in rows])
    return ids, mask


def first_batch(path, batch):
    params = dict(path.core.named_parameters())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = path.forward_hidden(batch[:, :-1], num_loops=LOOPS)[0]
        loss = vocabulary_loss(path, h, batch[:, 1:], 0)
    grads = torch.autograd.grad(loss, list(params.values()))
    require(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in grads), "Nonfinite probe")
    require(all(p.grad is None for p in path.parameters()), "Probe retained gradients")
    return h.detach(), dict(zip(params, grads, strict=True)), loss.item()


def check_arm(path, arm, data, reference):
    initial = _fingerprint(path)
    path.cuda()
    opt = optimizer(path.core, arm)
    rows = {}
    for stage, batches in data.items():
        schedule = WSDSchedule(len(batches), 24, 96)
        for step in range(len(batches)):
            set_rates(opt, schedule, step)
            require(
                all(group["lr"] == group["peak"] * schedule.lr_multiplier(step) for group in opt.param_groups),
                "Schedule drift",
            )
        hidden, grads, loss = first_batch(path, batches[0].cuda())
        if arm == "control":
            reference[stage] = hidden, grads
        baseline, shared = reference[stage]
        temp_grad = grads.pop("temperature", None)
        require(
            torch.equal(hidden, baseline)
            and grads.keys() == shared.keys()
            and all(torch.equal(g, shared[k]) for k, g in grads.items()),
            "Mismatched starting computation",
        )
        if arm == "temperature":
            require(temp_grad is not None and temp_grad.item() != 0, "Inactive temperature")
        rows[stage] = dict(
            loss=round(loss, 6),
            match_grad=scalar(grads["match.weight"].norm()),
            write_grad=scalar(grads["base.write.weight"].norm()),
        )
        if temp_grad is not None:
            rows[stage]["temperature_grad"] = round(temp_grad.item(), 9)
    require(not opt.state and _fingerprint(path.cpu()) == initial, "Unexpected optimizer or model change")
    return rows


def cue_gap(x, mask):
    """Query to demonstrated cue-end cosine, averaged separately over matching and other outcomes."""
    cos = torch.nn.functional.cosine_similarity(x[:, -1:], x[:, 2:60:5], dim=-1)
    return scalar(cos[mask].mean() - cos[~mask].mean())


@torch.inference_mode()
def attention(path, ids, mask):
    path.cuda()
    saved = []
    handle = path.core.match.register_forward_hook(lambda m, args, y: saved.append((args[0], y)))
    try:
        x = path.prelude(path.embedder.embed(ids), path.rope, is_causal=True)[0]
        path.core(x, LOOPS)
    finally:
        handle.remove()
        path.cpu()
    features, raw = saved[0]
    p = distribution(raw)
    mass = masses(p, mask)
    gaps = dict(prelude=cue_gap(x, mask), local=cue_gap(features, mask))
    return dict(match=scalar(mass["match"]), other=scalar(mass["other_outcomes"]), entropy=scalar(entropy(p))), gaps


def run(a):
    require(not a.dest.exists(), "Choose an unused output file")
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    ids, mask = monitor(tok)
    prefixes = {tuple(x) for x in ids[:, :WIDTH].tolist()}
    ids, mask = ids.cuda(), mask.cuda()
    results = {}
    starts = {}
    for parent_seed, assigned in PAIRS.items():
        base, _, parent = make(a.root, a.wheels, parent_seed, "uniform")
        frozen = _fingerprint(parent)
        live = Sessions(parent, tok)
        require(live.measure() == LIVE, "Initial memory drift")
        cross = {}
        paired = {}
        gaps = None
        for seed in (s for group in PAIRS.values() for s in group):
            control = build(parent, base.core, seed, "control")
            matcher = _fingerprint(control.core.match)
            require(starts.setdefault(seed, matcher) == matcher, "Cross-parent matcher drift")
            cross[seed], measured = attention(control, ids, mask)
            require(gaps is None or gaps == measured, "Pre-projection features drifted")
            gaps = measured
            if seed not in assigned:
                continue
            data = curriculum(tok, seed, text)
            for rows in data.values():
                require(all(tuple(x) not in prefixes for x in rows.view(-1, WIDTH).tolist()), "Monitor overlap")
            hashes = {stage: digest(rows) for stage, rows in data.items()}
            reference = {}
            for arm in ARMS:
                path = control if arm == "control" else build(parent, base.core, seed, arm)
                require(_fingerprint(path.core.match) == matcher, "Matcher drift")
                entries = count(parent) + sum(p.numel() for p in path.core.parameters())
                require(entries <= LIMIT, "Over 3M")
                probes = check_arm(path, arm, data, reference)
                print(parent_seed, seed, arm, entries, probes["rehearsal"], flush=True)
                if arm == "temperature":
                    paired[seed] = dict(start=_fingerprint(control), streams=hashes, probes=probes)
            require(hashes == {stage: digest(rows) for stage, rows in data.items()}, "Mutated stream")
        live.revise()
        require(live.measure() == LIVE and frozen == _fingerprint(parent), "Protected reader drift")
        results[parent_seed] = dict(parent=frozen, wheel=_fingerprint(base), cross=cross, paired=paired, cue_gap=gaps)
    require(len(set(starts.values())) == 6, "Repeated matcher")
    save(
        a.dest,
        dict(
            optimizer_steps=0,
            arms=ARMS,
            planned_targets_per_fit=TARGETS,
            stages=LENGTHS,
            monitor=digest(ids.cpu()),
            matchers=starts,
            parents=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "wheels", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
