"""Bounded readout pilot. Requires an independently issued release specific to this revision."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from curriculum5q.allocation import ROOT, check
from dev_slm.data.development_sources import sha
from dev_slm.train import development_runtime as rt
from dev_slm.train import pilot
from dev_slm.train.development import Pilot, atomic, digest
from dev_slm_readout.metrics import segment_loss, summarize
from dev_slm_readout.model import setup
from dev_slm_readout.rehearse import candidate
from readiness5t.boundary import strict
from readiness5t.contract import isolated, read
from release5u import policy
from release5u.delivery import prepare
from release5u.driver import exclusive
from release5u.image import Image
from release5u.journal import Position, append
from release5u.storage import resume, save, verify


def stack(ck):
    return dict(candidate(ck), pilot_driver=sha(__file__), stop=31)


def authorize(args):
    cfg = policy.issued()
    revision = pilot.revision()
    spec = stack(args.ck)
    root, image = args.root.resolve(), args.image.resolve()
    files = [p.resolve() for p in (args.release, args.review, args.owner, args.tokenizer, args.ck)]
    check(
        root.parent == (ROOT / "runs").resolve()
        and not args.root.is_symlink()
        and not root.is_relative_to(image)
        and not image.is_relative_to(root)
        and len(set(files)) == len(files)
        and all(not p.is_relative_to(root) and not p.is_relative_to(image) for p in files)
        and sha(args.release) == cfg["release_sha256"]
        and sha(args.review) == cfg["review_sha256"]
        and sha(args.tokenizer) == spec["tokenizer"]
        and sha(image / "image.json") == spec["image"],
        "Untrusted readout assets or approval",
    )
    policy.decision(cfg, spec, read(args.release), read(args.review))
    contract = dict(
        spec,
        mode="production",
        policy=policy.PIN,
        root=str(root),
        directory=str(image),
        revision=revision,
        release=cfg["release_sha256"],
        approval=cfg["review_sha256"],
        environment=pilot.environment(),
    )
    grant = pilot.read_owner(args.owner, args.owner_sha256, contract)
    check(grant.get("decisions") == cfg["owner_decisions"] and grant["last"] <= 31, "Outside initial pilot")
    return contract, grant


def update(runtime, batches, plan, contract, guard):
    policy.issued()
    guard()
    strict(contract)
    check(
        contract["mode"] == "production"
        and 1 <= plan["update"] <= 31
        and len(batches) == 4
        and all(b.stats["physical"] == 8192 and not b.stats["fixture"] for b in batches),
        "Invalid live batch",
    )
    model, opt, ema, schedule = runtime
    model.core.unmerge_entry_lora()
    model.train()
    opt.zero_grad()
    u = plan["update"]
    rt.check_groups(runtime, u - 1, opt.state_dict(), live=True)
    rows = []
    for batch in batches:
        loss, stats = segment_loss(model, batch, plan["loops"])
        (loss / 4).backward()
        rows.append(stats)
    health = summarize(rows, plan["loops"])
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), Pilot().clip, error_if_nonfinite=True))
    check(norm > 0 and health["loss"] > 0, "Bad loss or gradient")
    opt.set_lr_multiplier(schedule.lr_multiplier(u - 1))
    rt.check_groups(runtime, u, opt.state_dict(), live=True)
    expected = rt.expected_slots(opt, rt.optimizer_slots(opt.state_dict()))
    guard()
    policy.issued()
    opt.step()
    model.clamp_null_mem_bias()
    opt.zero_grad()
    check(rt.optimizer_slots(opt.state_dict()) == expected, "Optimizer did not advance")
    ema.update(model, step=u - 1)
    rt.validate_numerics(runtime, u)
    return dict(health, gradient_norm=norm, lr=opt.base_lr * schedule.lr_multiplier(u - 1))


def run(args, contract, grant):
    root = args.root.resolve()
    check(authorize(args) == (contract, grant), "Grant drift")
    fresh = args.action == "start"
    if fresh:
        check(not root.exists(), "Use a fresh directory")
        cursor, pin = 0, None
    else:
        check(read(root / "contract.json") == contract, "Contract changed")
        pointer = read(root / "latest.json")
        cursor, pin = pointer["update"], pointer["sha256"]
    policy.bounds(grant, cursor, args.action, pin)
    failure = root / "failure.json"
    if failure.exists():
        check(grant.get("recover") and grant.get("failure_sha256") == sha(failure), "Recovery not approved")
    check(not (root / "STOP").exists(), "Stopped")

    def guard():
        check(
            not (root / "STOP").exists() and not failure.exists() and authorize(args) == (contract, grant),
            "Stopped or grant changed",
        )
        strict(contract)

    random.seed(1701)
    np.random.seed(1701)
    torch.manual_seed(1701)
    corpus = Image(args.image, args.tokenizer, contract["image"])
    check(
        corpus.monitor == contract["monitor"] and corpus.allocation.fingerprint == contract["allocation"],
        "Monitor or allocation drift",
    )
    runtime = setup(args.ck, "cuda")
    model = runtime[0]
    pos = Position(weights=contract["tensors"])
    check(rt._fingerprint(model) == pos.weights, "Invalid initialization")
    if fresh:
        guard()
        root.mkdir(exist_ok=False)
        atomic(root / "contract.json", contract)
        (root / "journal.jsonl").touch(exist_ok=False)
        pin = save(root, runtime, pos, contract, None)
    else:
        if cursor:
            pos = resume(root, runtime, corpus.allocation, contract, pin)
        else:
            # The legacy replay constructor hardcodes the previous tier at update zero.
            # Rebuild from the exact random seed and verify the independently pinned snapshot.
            path = root / (pin + ".pt")
            check(
                len(pin) == 64
                and not set(pin) - set("0123456789abcdef")
                and not path.is_symlink()
                and sha(path) == pin,
                "Wrong initial snapshot",
            )
            data = torch.load(path, weights_only=True, map_location="cpu")
            check(verify(data, runtime, contract) == 0 and data["position"] == pos.record(), "Bad initial cursor")
            journal = root / "journal.jsonl"
            check(not journal.is_symlink(), "Invalid journal")
            if journal.stat().st_size:
                journal.rename(root / ("uncommitted-" + args.owner_sha256 + ".jsonl"))
                journal.touch(exist_ok=False)
        if failure.exists():
            failure.rename(root / ("interruption-" + args.owner_sha256 + ".json"))
    atomic(root / "grants" / (args.owner_sha256 + ".json"), grant)
    try:
        while pos.cursor.update < grant["last"]:
            guard()
            check(rt._fingerprint(model) == pos.weights, "Weight drift")
            _, _, plan, batches, delivery = prepare(corpus, pos.state, pos.cursor)
            health = update(runtime, batches, plan, contract, guard)
            weights = rt._fingerprint(model)
            validation = None
            if plan["save"]:
                loss, n = rt.ordinary(model, corpus.tok, corpus)
                validation = dict(vocabulary_loss=loss, validation_targets=n, monitor=digest(corpus.monitor))
            check(rt._fingerprint(model) == weights, "Validation changed weights")
            event = dict(
                previous=pos.chain,
                contract=digest(contract),
                delivery=delivery,
                health=health,
                feedback=None,
                battery=None,
                weights=weights,
                validation=validation,
            )
            guard()
            pos = append(root, pos, event, corpus.allocation, contract)
            print(pos.cursor.update, health, flush=True)
        pin = save(root, runtime, pos, contract, pin)
        return dict(update=pos.cursor.update, checkpoint=pin, totals=pos.totals)
    except Exception as exc:
        if not failure.exists():
            atomic(failure, dict(update=pos.cursor.update, reason=type(exc).__name__))
        raise


def dispatch(args):
    isolated()
    policy.issued()
    policy.configure(policy.scope())
    contract, grant = authorize(args)
    root = args.root.resolve()
    root.parent.mkdir(exist_ok=True)
    with exclusive(root):
        return run(args, contract, grant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "resume"))
    for field in ("root", "image", "tokenizer", "ck", "release", "review", "owner"):
        parser.add_argument(field, type=Path)
    parser.add_argument("owner_sha256")
    print(dispatch(parser.parse_args()))
