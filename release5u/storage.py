"""Checkpoint and paired journal recovery for both frozen inspection and production."""

import os
import random
import tempfile

import numpy as np
import torch

from curriculum5q.allocation import check
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import atomic, digest
from readiness5t.contract import read
from training5r.checkpoint import rng

from .journal import replay

SCHEMA = "unified-ten-checkpoint.1"


def verify(data, runtime, contract):
    pos = data["position"]
    u = pos["state"]["update"]
    slots = rt.optimizer_slots(data["optimizer"])
    check(
        data["schema"] == SCHEMA
        and digest(data["contract"]) == digest(contract)
        and rt.tensor_digest(data["model"]) == pos["weights"]
        and data["slots"] == slots
        and pos["cursor"]["update"] == pos["totals"]["update"] == u
        and bool(slots) == (contract["mode"] == "production" and u > 0),
        "Checkpoint scope",
    )
    rt.restore(pos["state"])
    rt.check_groups(runtime, u, data["optimizer"], live=True)
    rt.validate_numerics(runtime, u, data)
    return u


def save(root, runtime, pos, contract, previous):
    model, opt, ema, _ = runtime
    u = pos.state["update"]
    pointer = root / "latest.json"
    if previous is None:
        check(u == 0 and not pointer.exists(), "Expected a fresh run")
    else:
        prior = read(pointer)
        check(
            prior["sha256"] == previous and prior["update"] < u and rt.sha(root / (previous + ".pt")) == previous,
            "Rollback or pointer drift",
        )
    check((root / "journal.jsonl").stat().st_size == pos.offset, "Uncommitted tail")
    data = dict(
        schema=SCHEMA,
        contract=contract,
        position=pos.record(),
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        slots=rt.optimizer_slots(opt.state_dict()),
        ema=ema.state_dict(),
        rng=rng(),
    )
    verify(data, runtime, contract)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    from pathlib import Path

    staged = Path(f.name)
    disk = torch.load(staged, map_location="cpu", weights_only=True)
    check(verify(disk, runtime, contract) == u and disk["position"] == data["position"], "Staged state drift")
    pin = rt.sha(staged)
    staged.replace(root / (pin + ".pt"))
    atomic(pointer, dict(sha256=pin, update=u))
    return pin


def resume(root, runtime, router, contract, pin):
    check(isinstance(pin, str) and len(pin) == 64 and not set(pin) - set("0123456789abcdef"), "Missing checkpoint pin")
    pointer = read(root / "latest.json")
    path = root / (pin + ".pt")
    journal = root / "journal.jsonl"
    check(
        pin == pointer["sha256"] and not path.is_symlink() and not journal.is_symlink() and rt.sha(path) == pin,
        "Untrusted checkpoint",
    )
    data = torch.load(path, map_location="cpu", weights_only=True)
    check(verify(data, runtime, contract) == pointer["update"], "Pointer drift")
    pos = replay(root, data["position"], router, contract)
    model, opt, ema, _ = runtime
    model.core.unmerge_entry_lora()
    model.load_state_dict(data["model"], strict=True)
    opt.load_state_dict(data["optimizer"])
    opt.zero_grad()
    ema.load_state_dict(data["ema"], device=next(model.parameters()).device)
    rt.validate_numerics(runtime, pointer["update"])
    rt.check_groups(runtime, pointer["update"], opt.state_dict(), live=True)
    check(
        rt._fingerprint(model) == pos.weights and rt.optimizer_slots(opt.state_dict()) == data["slots"],
        "Restored drift",
    )
    r = data["rng"]
    random.setstate(r["python"])
    np.random.set_state(tuple(r["numpy"]))
    torch.set_rng_state(r["torch"])
    if r["cuda"]:
        torch.cuda.set_rng_state_all(r["cuda"])
    # No destructive recovery before authenticating both the checkpoint and its entire committed prefix.
    with journal.open("r+b") as f:
        f.truncate(pos.offset)
        f.flush()
        os.fsync(f.fileno())
    return pos
