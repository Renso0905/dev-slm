"""Atomic held checkpoints. A trusted digest is required in addition to the local latest pointer."""

import json
import os
import random

import numpy as np
import torch

from curriculum5q.allocation import check
from dev_slm.data.development_sources import sha
from dev_slm.eval.generalization import tensor_digest
from dev_slm.train import telemetry
from dev_slm.train.development import atomic, restore
from dev_slm.train.numerics import check_groups, optimizer_slots, validate

SCHEMA = "held-5r.1"


def rng():
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, has_gauss, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def validate_payload(data, runtime, contract):
    check(
        data["schema"] == SCHEMA
        and data["contract"] == contract
        and contract["phase6"] == "hold"
        and contract["kind"] in ("synthetic_gpu", "delivery_only")
        and contract["training_authorized"] is False,
        "Checkpoint identity",
    )
    state = restore(data["state"])
    u = state["update"]
    counters = data["counters"]
    check(
        counters["update"] == u
        and counters["weights"] == tensor_digest(data["model"])
        and counters["slots"] == optimizer_slots(data["optimizer"])
        and data["controller"] == telemetry.controller_digest(state),
        "Unpaired checkpoint",
    )
    check(
        data["evidence"]["controller"] == data["controller"]
        and state.get("journal_cursor", 0) == u
        and state.get("journal", "") == data["evidence"]["chain"]
        and data["evidence"]["mode"] == ("simulation" if u else None),
        "Incorrect journal boundary",
    )
    check_groups(runtime, u, data["optimizer"], live=True)
    validate(runtime, u, data)
    return state


def save(root, runtime, state, counters, contract):
    u = state["update"]
    if (root / "latest.json").exists():
        check(json.loads((root / "latest.json").read_bytes())["update"] < u, "Checkpoint rollback")
    model, opt, ema, _ = runtime
    proof = telemetry.evidence(root, u)
    data = dict(
        schema=SCHEMA,
        contract=contract,
        state=state,
        controller=telemetry.controller_digest(state),
        evidence=proof,
        counters=counters,
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        ema=ema.state_dict(),
        rng=rng(),
    )
    validate_payload(data, runtime, contract)
    pending = root / "pending.tmp"
    with pending.open("wb") as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    staged = torch.load(pending, map_location="cpu", weights_only=True)
    validate_payload(staged, runtime, contract)
    check(staged["counters"] == counters and staged["state"] == state and staged["evidence"] == proof, "Staging drift")
    pin = sha(pending)
    pending.replace(root / (pin + ".pt"))
    atomic(root / "latest.json", dict(update=u, sha256=pin))
    return pin


def resume(root, runtime, contract, pin, verify):
    pointer = json.loads((root / "latest.json").read_bytes())
    check(len(pin) == 64 and not set(pin) - set("0123456789abcdef") and pointer["sha256"] == pin, "Untrusted pointer")
    path = root / (pin + ".pt")
    check(path.resolve().parent == root.resolve() and not path.is_symlink() and sha(path) == pin, "Damaged checkpoint")
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = validate_payload(data, runtime, contract)
    u = state["update"]
    check(pointer["update"] == u, "Pointer drift")
    telemetry.verify_evidence(root, u, data["evidence"])
    verify(state, data["counters"])
    model, opt, ema, _ = runtime
    model.core.unmerge_entry_lora()
    model.load_state_dict(data["model"], strict=True)
    opt.load_state_dict(data["optimizer"])
    opt.zero_grad()
    ema.load_state_dict(data["ema"], device=next(model.parameters()).device)
    validate(runtime, u)
    check_groups(runtime, u, opt.state_dict(), live=True)
    check(
        tensor_digest(model.state_dict()) == data["counters"]["weights"]
        and optimizer_slots(opt.state_dict()) == data["counters"]["slots"],
        "Restoration drift",
    )
    r = data["rng"]
    random.setstate(r["python"])
    np.random.set_state(tuple(r["numpy"]))
    torch.set_rng_state(r["torch"])
    if r["cuda"]:
        torch.cuda.set_rng_state_all(r["cuda"])
    telemetry.rewind(root, u, data["evidence"])
    return state, data["counters"]
