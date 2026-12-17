"""Validate the pilot's numerical state without loading or moving it."""

import math

import torch

from dev_slm.train.development import Pilot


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
