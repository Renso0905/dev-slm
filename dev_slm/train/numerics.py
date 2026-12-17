"""Validate the pilot's numerical state without loading or moving it."""

import math

import torch

from dev_slm.train.development import Pilot, digest
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule


def optimizer_slots(raw):
    return {f"{branch}/{i}": v["step"] for branch, part in raw.items() for i, v in part["state"].items()}


def expected_slots(optimizer, previous):
    """Each initialized parameter advances exactly when it has a gradient."""
    result = previous.copy()
    for branch in ("muon", "adamw"):
        index = 0
        for group in getattr(optimizer, branch).param_groups:
            for p in group["params"]:
                key = f"{branch}/{index}"
                if p.grad is not None:
                    result[key] = result.get(key, 0) + 1
                index += 1
    return result


def check_progress(previous, slots, elapsed):
    if any(k not in slots or not step <= slots[k] <= step + elapsed for k, step in previous.items()):
        raise ValueError("Optimizer history lost or step drift")
    if any(step > elapsed for k, step in slots.items() if k not in previous):
        raise ValueError("Optimizer step predates slot")


def check_groups(runtime, cursor, raw, *, live):
    """Reconstruct the contract without deriving expected settings from mutable groups."""
    model, opt, _, schedule = runtime
    spec = Pilot()
    expected = HybridMuonAdamW(model, lr=spec.lr, weight_decay=spec.decay)
    if opt.base_lr != expected.base_lr or opt.muon_base_lr != expected.muon_base_lr:
        raise ValueError("Optimizer base rate drift")
    if live:
        wsd = WSDSchedule(spec.updates, spec.wsd[0], spec.wsd[2], spec.wsd[3])
        if schedule != wsd:
            raise ValueError("Optimizer schedule drift")
        if cursor:
            expected.set_lr_multiplier(wsd.lr_multiplier(cursor - 1))
    reference = expected.state_dict()
    for branch in ("adamw", "muon"):
        if digest(raw[branch]["param_groups"]) != digest(reference[branch]["param_groups"]):
            raise ValueError("Optimizer settings or grouping drift")
        for a, b in zip(getattr(opt, branch).param_groups, getattr(expected, branch).param_groups, strict=True):
            if [id(p) for p in a["params"]] != [id(p) for p in b["params"]]:
                raise ValueError("Optimizer parameter order drift")


@torch.no_grad()
def validate(runtime, cursor, saved=None):
    """Check both serialized state before mutation and live tensors before commit."""
    model, optimizer, ema, _ = runtime
    spec = Pilot()
    checks = {}

    def tensor(value, shape, dtype, *, moment=False):
        if not torch.is_tensor(value) or value.shape != shape or value.dtype != dtype:
            raise ValueError("Invalid state tensor layout")
        if value.is_floating_point():
            ok = torch.isfinite(value).all()
            if moment:
                ok = ok & (value >= 0).all()
            checks.setdefault(value.device, []).append(ok)

    def config(values):
        if isinstance(values, dict):
            for value in values.values():
                config(value)
        elif isinstance(values, (tuple, list)):
            for value in values:
                config(value)
        elif isinstance(values, float) and not math.isfinite(values):
            raise ValueError("Nonfinite optimizer setting")
        elif torch.is_tensor(values):
            raise ValueError("Unexpected tensor setting")

    reference = model.state_dict()
    weights = reference if saved is None else saved["model"]
    if weights.keys() != reference.keys():
        raise ValueError("Invalid model keys")
    for name, v in reference.items():
        tensor(weights[name], v.shape, v.dtype)

    shadow = vars(ema) if saved is None else saved["ema"]
    start = sum(spec.wsd[:2])
    count = max(0, cursor - start)
    if (
        shadow["start_step"] != start
        or shadow["decay"] != spec.ema
        or type(shadow["num_updates"]) is not int
        or shadow["num_updates"] != count
        or set(shadow["shadow"]) != (set(reference) if count else set())
    ):
        raise ValueError("EMA schedule or key drift")
    for key, value in shadow["shadow"].items():
        tensor(value, reference[key].shape, reference[key].dtype)

    raw = optimizer.state_dict() if saved is None else saved["optimizer"]
    if set(raw) != {"adamw", "muon"}:
        raise ValueError("Wrong optimizer partition")
    for branch in ("adamw", "muon"):
        opt = getattr(optimizer, branch)
        groups = raw[branch]["param_groups"]
        config(groups)
        if len(groups) != len(opt.param_groups):
            raise ValueError("Optimizer group drift")
        params = {}
        for group, live in zip(groups, opt.param_groups, strict=True):
            if len(group["params"]) != len(live["params"]):
                raise ValueError("Optimizer group size drift")
            for idx, param in zip(group["params"], live["params"], strict=True):
                if idx != len(params):
                    raise ValueError("Optimizer index drift")
                params[idx] = param
        for idx, state in raw[branch]["state"].items():
            if idx not in params:
                raise ValueError("Unknown optimizer entry")
            fields = ("exp_avg", "exp_avg_sq") if branch == "adamw" else ("momentum_buffer", "second_momentum_buffer")
            if set(state) != {*fields, "step"} or type(state["step"]) is not int or not 1 <= state["step"] <= cursor:
                raise ValueError("Optimizer fields or step drift")
            shape = params[idx].shape
            tensor(state[fields[0]], shape, torch.float32)
            tensor(state[fields[1]], shape if branch == "adamw" else (shape[0], 1), torch.float32, moment=True)
    # One device synchronization per device, including on ordinary live updates.
    if any(not torch.stack(ok).all().item() for ok in checks.values()):
        raise ValueError("Nonfinite numerical state or negative second moment")
