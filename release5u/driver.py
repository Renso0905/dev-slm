"""Ten-source pilot entry point. All mutating actions require an issued release and bounded owner grant."""

import argparse
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from curriculum5q.allocation import check
from dev_slm.train import development_runtime as rt
from dev_slm.train import pilot
from dev_slm.train.development import ENDS, REVIEWS, SAVES, Pilot, atomic, digest
from dev_slm.train.trainer import development_loss
from readiness5t.boundary import frozen, strict
from readiness5t.contract import isolated, read

from .delivery import prepare
from .image import Image
from .journal import Position, append
from .policy import authorize, bounds, configure, issued, scope
from .storage import resume, save


def compute(runtime, batches, loops, contract, guard):
    model, opt, _, _ = runtime
    live = contract["mode"] == "production"
    if live:
        issued()
        guard()
    else:
        check(contract["mode"] == "frozen", "Bad runtime mode")
        frozen(runtime)
    strict(contract)
    check(
        len(batches) == 4 and all(b.stats["physical"] == 8192 and not b.stats["fixture"] for b in batches),
        "Invalid batch",
    )
    model.core.unmerge_entry_lora()
    model.train(live)
    opt.zero_grad()
    values = []
    with torch.set_grad_enabled(live):
        for batch in batches:
            loss, stats = development_loss(model, batch, loops)
            if live:
                (loss / 4).backward()
            values.append(stats)
            del loss
    health = dict(
        width=8,
        physical=32768,
        targets=sum(v["scored"][0] for v in values),
        loss=sum(v["loss"] for v in values) / 4,
        loops=loops,
    )
    check(0 < health["loss"] < float("inf"), "Loss outside range")
    if live:
        health["gradient_norm"] = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), Pilot().clip, error_if_nonfinite=True)
        )
    return health


def stage(corpus, runtime, pos, contract, guard):
    model, opt, ema, schedule = runtime
    live = contract["mode"] == "production"
    if live:
        issued()
    guard()
    strict(contract)
    check(
        rt._fingerprint(model) == pos.weights
        and corpus.pin == contract["image"]
        and corpus.monitor == contract["monitor"]
        and corpus.allocation.fingerprint == contract["allocation"],
        "Input or weight drift",
    )
    _, _, plan, batches, delivery = prepare(corpus, pos.state, pos.cursor)
    u = plan["update"]
    rt.check_groups(runtime, u - 1, opt.state_dict(), live=True)
    health = compute(runtime, batches, plan["loops"], contract, guard)
    check(health["targets"] == delivery["row"]["heads"][0], "Scored count drift")
    strict(contract)
    opt.set_lr_multiplier(schedule.lr_multiplier(u - 1))
    rt.check_groups(runtime, u, opt.state_dict(), live=True)
    if live:
        check(health["gradient_norm"] > 0, "Missing gradient")
        expected = rt.expected_slots(opt, rt.optimizer_slots(opt.state_dict()))
        guard()
        issued()
        opt.step()
        model.clamp_null_mem_bias()
        opt.zero_grad()
        check(rt.optimizer_slots(opt.state_dict()) == expected, "Wrong optimizer history")
    ema.update(model, step=u - 1)
    rt.validate_numerics(runtime, u)
    weights = rt._fingerprint(model)
    feedback = battery = validation = None
    if u in REVIEWS:
        from dev_slm.eval.development_review import review

        state = rt.restore(pos.state)
        check(rt.plan_update(state) == plan, "Changed plan")
        feedback = review(model, corpus.tok, state)
    if plan["save"]:
        loss, n = rt.ordinary(model, corpus.tok, corpus)
        validation = dict(vocabulary_loss=loss, validation_targets=n, monitor=digest(corpus.monitor))
    if live and u in ENDS:
        from dev_slm.eval.development_review import battery as assess

        battery = assess(model, corpus.tok, plan["review_seed"])
    strict(contract)
    if not live:
        frozen(runtime)
    check(rt._fingerprint(model) == weights, "Evaluation changed weights")
    return dict(
        contract=digest(contract),
        previous=pos.chain,
        delivery=delivery,
        weights=weights,
        health=health,
        feedback=feedback,
        battery=battery,
        validation=validation,
    )


@contextmanager
def exclusive(root):
    # An OS lock survives no process, including a crash during recovery.
    path = root.parent / ("." + root.name + ".lock")
    check(not path.is_symlink(), "Invalid lock")
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def dispatch(args):
    isolated()
    issued()
    configure(scope())
    contract, grant = authorize(args)
    root = args.root.resolve()
    root.parent.mkdir(exist_ok=True)
    with exclusive(root):
        return execute(args, contract, grant)


def execute(args, contract, grant):
    check(authorize(args) == (contract, grant), "Changed dispatch")
    root = args.root.resolve()
    corpus = Image(args.image, args.tokenizer, contract["image"])
    fresh = args.action == "start"
    if fresh:
        check(not root.exists(), "Run already exists")
        cursor, pin = 0, None
    else:
        check(read(root / "contract.json") == contract, "Run contract drift")
        pointer = read(root / "latest.json")
        cursor, pin = pointer["update"], pointer["sha256"]
    bounds(grant, cursor, args.action, pin)
    failure = root / "failure.json"

    def guard():
        check(
            not (root / "STOP").exists() and not failure.exists() and authorize(args) == (contract, grant),
            "Stopped or scope drift",
        )
        strict(contract)

    check(not (root / "STOP").exists(), "Stopped")
    if failure.exists():
        check(grant.get("recover") and grant.get("failure_sha256") == rt.sha(failure), "Recovery decision needed")
    random.seed(1701)
    np.random.seed(1701)
    torch.manual_seed(1701)
    runtime = rt.setup(args.ck, "cuda")
    if fresh:
        guard()
        root.mkdir(exist_ok=False)
        atomic(root / "contract.json", contract)
        (root / "journal.jsonl").touch(exist_ok=False)
        pos = Position()
        pin = save(root, runtime, pos, contract, None)
    else:
        pos = resume(root, runtime, corpus.allocation, contract, pin)
        if failure.exists():
            failure.rename(root / ("interruption-" + args.owner_sha256 + ".json"))
    atomic(root / "grants" / (args.owner_sha256 + ".json"), grant)
    try:
        guard()
        if args.action == "finalize":
            check(pos.totals["windows"] == contract["windows"], "Final ledger mismatch")
            summary = pilot.export_ema(
                root / "evaluation-ema.pt", runtime[0], runtime[2], pos.state, contract, contract["plan"], receipt=grant
            )
            atomic(root / "delivery.json", dict(export=summary["state_sha256"], checkpoint=pin, totals=pos.totals))
            return summary
        committed = digest(pos.record())
        slots = rt.optimizer_slots(runtime[1].state_dict())
        while pos.cursor.update < grant["last"]:
            check(
                committed == digest(pos.record()) and slots == rt.optimizer_slots(runtime[1].state_dict()),
                "Committed state drift",
            )
            event = stage(corpus, runtime, pos, contract, guard)
            guard()
            pos = append(root, pos, event, corpus.allocation, contract)
            committed = digest(pos.record())
            slots = rt.optimizer_slots(runtime[1].state_dict())
            if pos.cursor.update in SAVES or pos.cursor.update == grant["last"]:
                pin = save(root, runtime, pos, contract, pin)
        return dict(update=pos.cursor.update, checkpoint=pin, totals=pos.totals)
    except Exception as exc:
        if not failure.exists():
            atomic(failure, dict(update=pos.cursor.update, reason=type(exc).__name__))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("start", "resume", "finalize"))
    for name in ("root", "image", "tokenizer", "ck", "release", "review", "owner"):
        p.add_argument(name, type=Path)
    p.add_argument("owner_sha256")
    print(dispatch(p.parse_args()))
