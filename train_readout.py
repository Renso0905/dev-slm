"""Bounded local training requests on the reviewed unified readout trajectory."""

import argparse
import json
import math
import random
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import pilot_readout
import readout_budget
import readout_journal
import readout_review
from curriculum5q.allocation import ROOT, check
from dev_slm.data.development_sources import sha
from dev_slm.data.worlds import DOMAINS, WorldGenerator
from dev_slm.eval.development_review import cases, measure, needs_baseline, retest, variant
from dev_slm.eval.generalization import parse_action
from dev_slm.eval.transfer_metrics import summarize as summarize_transfer
from dev_slm.eval.world_probes import probes
from dev_slm.train import development_runtime as rt
from dev_slm.train import pilot
from dev_slm.train.development import ENDS, REVIEWS, SKILLS, Pilot, atomic, digest, seed, selected, ticket
from dev_slm_readout.metrics import segment_loss, summarize
from dev_slm_readout.model import setup
from readiness5t.boundary import strict
from readiness5t.contract import isolated, read
from release5u import policy
from release5u.delivery import prepare
from release5u.driver import exclusive
from release5u.image import Image
from release5u.journal import encode, transition
from release5u.report import REPORT
from release5u.storage import resume, save, verify

SOURCE = ROOT / "runs/pilot-readout-001"
DEST = ROOT / "runs/readout-training"
PIN = "be03e5c0a28de76e498388ecc1eb7d25e0ec862644867ad437f8bd1679626013"
LOG = "546755f3814561387f0167ad47cdcc4eadd56128affa75e028c2090e9f5234e0"
PARENT = "06424312541e11e97421969f7a676adea95eee57e5c30a2d40ed00f5bccf2f0c"

PILOT_FILES = ROOT / "runs/review-readout"
LAST = Pilot().updates
LEGACY_DRIVER = "f3067b63acfea5409d2f9a480c167c1f841324faeeb519a9dc8fbb1be3c85959"
LEGACY_STACK = "fee0d8d25f0475461563b149d295729beef3b7c026203c9b262db9ea0ce665d0"
STEP100 = "bf7fa65fcd33e439d18baafc75aa07978b160e2426881bda0d6105b6b3b978cb"
V2_DRIVER = "863953e4043c67fdb45d93e82820ca3723a5a2fb27862de2d04b9e06e02f541a"
V2_STACK = "01458d65f4a08858aded41f2f4c25aebe61646d5723c50d8e7f0972ac1503706"


def limits(start, *, to=None, updates=None, minutes=None, hours=None):
    check(sum(x is not None for x in (to, updates, minutes, hours)) == 1, "Choose exactly one limit")
    check(31 <= start < LAST, "Outside the reviewed trajectory")
    if to is not None or updates is not None:
        target = to if to is not None else start + updates
        check(type(target) is int and start < target <= LAST, "Target must advance within the training budget")
        return target, None
    seconds = hours * 3600 if hours is not None else minutes * 60
    check(math.isfinite(seconds) and seconds > 0, "Invalid duration")
    return LAST, seconds


def can_advance(current, target, deadline):
    return current < target and (deadline is None or monotonic() < deadline)


def request_scope(contract, cursor):
    """Keep the trajectory origin distinct from the first update in this request."""
    check(contract["first"] == 32 and 31 <= cursor < contract["stop"], "Outside continuation")
    return dict(contract, trajectory_first=contract["first"], first=cursor + 1)


def check_request(path, request_hash, contract, cursor, pin, grant):
    request = pilot.read_owner(path, request_hash, request_scope(contract, cursor))
    policy.bounds(request, cursor, "resume", pin)
    check(request == grant, "Changed training request")


def journal_origin(contract, recorded, cursor, pin):
    """An upgrade may change only the driver and release identity after verified update 100."""
    if recorded == contract:
        return contract
    expected = dict(contract, continuation=LEGACY_DRIVER, continuation_release=LEGACY_STACK)
    check(
        recorded == expected and cursor >= 100 and (cursor != 100 or pin == STEP100),
        "Wrong pilot history or migration checkpoint",
    )
    return expected


def specification(previous):
    return dict(
        previous,
        schema="unified-readout-continuation.2",
        parent=digest(previous),
        checkpoint=PIN,
        journal=LOG,
        source_contract=PARENT,
        first=32,
        stop=LAST,
        continuation=digest(
            dict(
                driver=sha(__file__),
                review=sha(readout_review.__file__),
                budget=sha(readout_budget.__file__),
                journal=sha(readout_journal.__file__),
            )
        ),
        review_families=64,
        review_loops=8,
    )


def source_contract(args):
    check(
        not SOURCE.is_symlink()
        and sha(SOURCE / "contract.json") == PARENT
        and sha(SOURCE / "journal.jsonl") == LOG
        and sha(SOURCE / (PIN + ".pt")) == PIN
        and read(SOURCE / "latest.json") == dict(update=31, sha256=PIN),
        "Source checkpoint drift",
    )
    old = read(SOURCE / "contract.json")
    previous = pilot_readout.stack(args.ck)
    cfg = policy.issued()
    check(
        old["root"] == str(SOURCE.resolve())
        and old["mode"] == "production"
        and old["policy"] == policy.PIN
        and old["release"] == cfg["release_sha256"]
        and old["approval"] == cfg["review_sha256"]
        and old["directory"] == str(args.image.resolve())
        and old["environment"] == pilot.environment()
        and all(old[k] == v for k, v in previous.items())
        and sha(args.tokenizer) == previous["tokenizer"]
        and sha(args.image / "image.json") == previous["image"],
        "Incompatible source or environment",
    )
    return old, specification(previous)


def contract_for(args, old, spec):
    from readout_deployment import APPROVED_STACK

    cfg = policy.issued()
    release = PILOT_FILES / "proposed-release.json"
    review = PILOT_FILES / "owner-review.json"
    check(sha(release) == cfg["release_sha256"] and sha(review) == cfg["review_sha256"], "Wrong parent approval")
    policy.decision(cfg, pilot_readout.stack(args.ck), read(release), read(review))
    check(
        digest(spec) == APPROVED_STACK
        and spec["parent"] == digest(read(release)["stack"])
        and spec["checkpoint"] == PIN
        and spec["stop"] == LAST
        and not DEST.is_symlink()
        and DEST.resolve().parent == (ROOT / "runs").resolve(),
        "Unapproved continuation",
    )
    return dict(
        spec,
        mode="production",
        policy=policy.PIN,
        root=str(DEST.resolve()),
        directory=old["directory"],
        environment=old["environment"],
        continuation_release=APPROVED_STACK,
        source_release=old["release"],
        source_approval=old["approval"],
    )


def restore_parent(runtime, corpus, old):
    # Recovery may remove a torn tail. Never permit writes in the original run.
    with tempfile.TemporaryDirectory(dir=ROOT / "runs") as folder:
        for name in ("journal.jsonl", "latest.json", PIN + ".pt"):
            shutil.copyfile(SOURCE / name, Path(folder) / name)
        pos = resume(Path(folder), runtime, corpus.allocation, old, PIN)
        check(
            pos.cursor.update == 31
            and pos.state["update"] == 31
            and not pos.state["reviews"]
            and sha(Path(folder) / "journal.jsonl") == LOG,
            "Wrong start",
        )
        data = torch.load(Path(folder) / (PIN + ".pt"), map_location="cpu", weights_only=True)
        check_state(runtime, data)
    # The new journal chains from the last event at 31 with its own byte offsets.
    return replace(pos, offset=0)


def check_state(runtime, data):
    check(rt._fingerprint(runtime[0]) == data["position"]["weights"], "Wrong model")
    for key, group in runtime[1].state_dict().items():
        saved = data["optimizer"][key]
        check(group["param_groups"] == saved["param_groups"], "Optimizer settings changed")
        torch.testing.assert_close(group["state"], saved["state"], check_device=False, rtol=0, atol=0)
    torch.testing.assert_close(runtime[2].state_dict(), data["ema"], check_device=False, rtol=0, atol=0)


def load_data(args, old):
    corpus = Image(args.image, args.tokenizer, old["image"])
    trace = args.image.parent / "stream.json"
    check(
        sha(trace) == read(REPORT)["evidence"]["stream"]
        and corpus.monitor == old["monitor"]
        and corpus.allocation.fingerprint == old["allocation"],
        "Different curriculum",
    )
    return corpus, read(trace)


def preflight(args):
    policy.configure(policy.scope())
    old, spec = source_contract(args)
    contract_for(args, old, spec)
    strict(old)
    corpus, trace = load_data(args, old)
    runtime = setup(args.ck, "cuda")
    pos = restore_parent(runtime, corpus, old)
    state, cursor = pos.state, pos.cursor
    total = 0
    for u in range(32, 101):
        state, cursor, plan, _, delivery = prepare(corpus, state, cursor)
        check(delivery == trace[u - 1] and plan["update"] == u, "Schedule drift")
        total += delivery["row"]["heads"][0]
    check(total == 2127289 and not state["reviews"] and rt._fingerprint(runtime[0]) == pos.weights, "Drift")
    print("Verified parent, all 69 deliveries and", total, "new targets. Zero optimizer steps.")


class ReviewReader(readout_review.RankedReader):
    """Keep free responses in RAM only until per-trial diagnostics have been counted."""

    def respond(self, *args, **kwargs):
        result = super().respond(*args, **kwargs)
        self.count += 1
        if self.replies is not None:
            self.replies.append(result[0])
        if self.count % 64 == 0:
            self.guard()
            print(self.skill, self.count, "development responses", flush=True)
        return result


def diagnostics(tok, address, i, replies, official):
    # Independently score the same free responses after measurement. No new model calls.
    g = WorldGenerator(address, "development")
    outcomes = [dict(correct=0, invalid=0, total=0, families=0) for _ in range(2)]
    check(len(replies) == 512, "Partial review")
    it = iter(replies)
    for j in range(64):
        group = list(cases(g, (j + address) % 4, j, i, 0, tok))
        check(len(group) == 4, "Unexpected family")
        for style, row in enumerate(outcomes):
            complete = True
            for case in group:
                p = variant(case, style, 0)
                action = parse_action(next(it), p.options)
                row["correct"] += int(action == p.expected)
                row["invalid"] += int(action is None)
                row["total"] += 1
                complete &= action == p.expected
            row["families"] += int(complete)
    for k, row in zip(("names", "wording"), outcomes, strict=True):
        check(official[k] == [row["families"], 64], "Free-response reconciliation failed")
    return dict(original=outcomes[0], reworded=outcomes[1])


@torch.inference_mode()
def review(model, tok, state, guard, *, n=64, bounded=False):
    start = readout_budget.monotonic()
    snapshot = rt._fingerprint(model)
    t = ticket(state, snapshot)
    was_training = model.training
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Fence and clear gradients before review")
    try:
        reader = ReviewReader(model.eval(), tok, loops=8)
        reader.guard, reader.count, reader.replies, reader.skill = guard, 0, None, "retention"
        if bounded:
            return readout_budget.collect(reader, state, t, start)
        results, retention, detail = {}, {}, {}
        for i, k in enumerate(state["skills"]):

            def separate(d, size, stream, i=i):
                address = seed(t["seed"], i, d, "retention", stream)
                return readout_review.measure_exact(reader, address, i, d, size, False)["names"]

            for b in k["baselines"]:
                d = b["difficulty"]
                score = b["score"]
                if score["families"] != 1024:
                    raise ValueError("Uncalibrated live baseline")
                retention[f"{i}/{d}"] = retest(
                    [score["complete"], 1024],
                    lambda size, stream, d=d, separate=separate: separate(d, size, stream),
                )
            if i in selected(state["update"]):
                d = k["difficulty"]
                address = seed(t["seed"], i, "fresh")
                reader.skill = SKILLS[i]
                reader.count = 0
                reader.replies = [] if state["update"] == 100 else None
                # The first review reports individual answers in addition to complete sets.
                evaluate = measure if reader.replies is not None else readout_review.measure_exact
                r = evaluate(reader, address, i, d, n)
                if reader.replies is not None:
                    detail[SKILLS[i]] = diagnostics(tok, address, i, reader.replies, r)
                reader.replies = None
                reader.skill = "retention"
                if needs_baseline(state, i) and n >= 64 and r["names"][0] >= 0.8 * n and r["wording"][0] >= 0.7 * n:
                    r["baseline"] = separate(d, 1024, "baseline")
                results[SKILLS[i]] = r
        return dict(**t, results=results, retention=retention), detail
    finally:
        model.core.unmerge_entry_lora()
        model.train(was_training)
        if rt._fingerprint(model) != snapshot or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Review changed model or gradients")


@torch.inference_mode()
def battery(model, tok, address, guard, per_domain=16):
    """Phase diagnostics stay separate from decisions and use fresh development families."""

    was_training = model.training
    snapshot = rt._fingerprint(model)
    try:
        reader = ReviewReader(model.eval(), tok, loops=8)
        reader.guard, reader.count, reader.replies, reader.skill = guard, 0, None, "battery"
        gen = WorldGenerator(seed(address, "battery"), "development")
        rows = []
        for domain, spec in enumerate(DOMAINS["development"]):
            for j in range(per_domain):
                for p in probes(gen, domain, j):
                    row, _ = reader.ranked_trial(p)
                    rows.append(dict(row, domain=spec.noun, world=j))
        report = summarize_transfer(rows, seed=address, draws=10000)
        report.pop("prior_action_counts", None)
        return report
    finally:
        model.core.unmerge_entry_lora()
        model.train(was_training)
        if rt._fingerprint(model) != snapshot:
            raise RuntimeError("Diagnostic changed state")


def update(runtime, batches, plan, contract, guard):
    policy.issued()
    guard()
    strict(contract)
    check(
        contract["mode"] == "production"
        and 32 <= plan["update"] <= LAST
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


def review_history(contract, u, pin):
    """Return the contract for each journal interval and its verified end checkpoint."""
    recorded = read(DEST / "contract.json")
    if recorded == contract:
        return [(LAST, contract, None)]
    previous = dict(contract, continuation=V2_DRIVER, continuation_release=V2_STACK)
    origin = journal_origin(previous, recorded, u, pin)
    segments = []
    if origin != previous:
        segments.append((100, origin, STEP100))
        if u > 100:
            check(read(DEST / "contract-v2.json") == previous, "Changed continuation contract")
    migration = DEST / "contract-v3.json"
    anchor = None
    if u > 305 or migration.exists():
        record = read(migration)
        anchor = record.get("checkpoint_305")
        check(
            u >= 305
            and record == dict(contract=contract, checkpoint_305=anchor)
            and isinstance(anchor, str)
            and len(anchor) == 64
            and not set(anchor) - set("0123456789abcdef")
            and (u > 305 or anchor == pin),
            "Changed review migration",
        )
    return [*segments, (305, previous, anchor), (LAST, contract, None)]


def record_review_upgrade(contract, start, pin):
    """Only after load_tail has authenticated the entire saved run, on a new training request."""
    if read(DEST / "contract.json") == contract:
        return
    migration = DEST / "contract-v3.json"
    if not migration.exists():
        check(start == 305, "Expected verified update 305")
        atomic(migration, dict(contract=contract, checkpoint_305=pin))
    review_history(contract, start, pin)


def load_tail(runtime, corpus, contract, parent, latest):
    u, pin = latest["update"], latest["sha256"]
    check(31 <= u <= LAST and len(pin) == 64 and not set(pin) - set("0123456789abcdef"), "Invalid pointer")
    path = DEST / (pin + ".pt")
    log = DEST / "journal.jsonl"
    check(
        not path.is_symlink() and not log.is_symlink() and sha(path) == pin,
        "Wrong checkpoint or contract",
    )
    segments = review_history(contract, u, pin)
    if u == 31:
        check(pin == PIN and log.stat().st_size == 0, "Uncommitted start")
        return parent
    disk = torch.load(path, map_location="cpu", weights_only=True)
    active = next(c for end, c, _ in segments if u <= end)
    check(verify(disk, runtime, active) == u, "Checkpoint cursor mismatch")
    pos = parent
    with log.open("rb") as stream:
        for update_id in range(32, u + 1):
            raw = stream.readline()
            event = json.loads(raw)
            check(raw == encode(event), "Journal bytes changed")
            end, scope, boundary = next(segment for segment in segments if update_id <= segment[0])
            replay = readout_journal.transition if scope == contract else transition
            pos = replay(pos, event, corpus.allocation, scope)
            if update_id == end and boundary is not None and end < u:
                anchor = DEST / (boundary + ".pt")
                check(not anchor.is_symlink() and sha(anchor) == boundary, "Changed migration checkpoint")
                snapshot = torch.load(anchor, map_location="cpu", weights_only=True)
                check(
                    verify(snapshot, runtime, scope) == end and snapshot["position"] == pos.record(),
                    f"Changed history through update {end}",
                )
        check(not stream.read(1) and digest(pos.record()) == digest(disk["position"]), "Unpaired journal")
    model, opt, ema, _ = runtime
    model.core.unmerge_entry_lora()
    model.load_state_dict(disk["model"], strict=True)
    opt.load_state_dict(disk["optimizer"])
    opt.zero_grad()
    ema.load_state_dict(disk["ema"], device=next(model.parameters()).device)
    check_state(runtime, disk)
    rt.validate_numerics(runtime, u)
    rt.check_groups(runtime, u, opt.state_dict(), live=True)
    rng = disk["rng"]
    random.setstate(rng["python"])
    np.random.set_state(tuple(rng["numpy"]))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return pos


def head():
    if not DEST.exists():
        check(not (ROOT / "runs/readout-receipt.json").exists(), "Missing continuation directory")
        return dict(update=31, sha256=PIN)
    pointer = read(DEST / "latest.json")
    check(read(ROOT / "runs/readout-receipt.json") == pointer, "Recovery pin mismatch")
    return pointer


def publish(runtime, pos, contract, previous):
    pin = save(DEST, runtime, pos, contract, previous)
    atomic(ROOT / "runs/readout-receipt.json", dict(update=pos.cursor.update, sha256=pin))
    print("checkpoint", pos.cursor.update, pin, flush=True)
    return pin


def step(runtime, corpus, pos, contract, guard, trace):
    model = runtime[0]
    check(rt._fingerprint(model) == pos.weights, "Unexpected weights")
    state, _, plan, batches, delivery = prepare(corpus, pos.state, pos.cursor)
    u = plan["update"]
    check(u == pos.cursor.update + 1, "Out of order")
    if u <= 100:
        check(trace[u - 1] == delivery, "Wrong delivery")
    health = update(runtime, batches, plan, contract, guard)
    weights = rt._fingerprint(model)
    feedback = validation = panel = None
    if u in REVIEWS:
        print("review", u, flush=True)
        feedback, detail = review(model, corpus.tok, state, guard, bounded=u != LAST)
        if detail:
            health["diagnostics"] = detail
    if u == LAST:
        print("validation", u, flush=True)
        loss, n = rt.ordinary(model, corpus.tok, corpus)
        validation = dict(vocabulary_loss=loss, validation_targets=n, monitor=digest(corpus.monitor))
        panel = battery(model, corpus.tok, plan["review_seed"], guard)
    check(rt._fingerprint(model) == weights, "Evaluation changed weights")
    guard()
    event = dict(
        previous=pos.chain,
        contract=digest(contract),
        delivery=delivery,
        health=health,
        feedback=feedback,
        battery=panel,
        weights=weights,
        validation=validation,
    )
    pos = readout_journal.append(DEST, pos, event, corpus.allocation, contract)
    print("update", u, "loss", round(health["loss"], 5), "gradient", round(health["gradient_norm"], 5), flush=True)
    return pos


def session(args):
    started = monotonic()
    policy.configure(policy.scope())
    old, spec = source_contract(args)
    contract = contract_for(args, old, spec)
    revision = pilot.revision()
    strict(contract)
    with exclusive(DEST):
        latest = head()
        start = latest["update"]
        pin = latest["sha256"]
        if not args.verify:
            target, seconds = limits(start, to=args.to, updates=args.updates, minutes=args.minutes, hours=args.hours)
            check(not (DEST / "failure.json").exists() and not (DEST / "STOP").exists(), "Stopped; inspect run first")
        runtime = setup(args.ck, "cuda")
        corpus, trace = load_data(args, old)
        parent = restore_parent(runtime, corpus, old)
        pos = load_tail(runtime, corpus, contract, parent, latest) if DEST.exists() else parent
        check(pos.state["update"] == start, "Restore mismatch")
        print("restored", start, pin, flush=True)
        if args.verify:
            return latest
        if DEST.exists():
            record_review_upgrade(contract, start, pin)
        if not DEST.exists():
            DEST.mkdir(exist_ok=False)
            atomic(DEST / "contract.json", contract)
            shutil.copyfile(SOURCE / (PIN + ".pt"), DEST / (PIN + ".pt"))
            (DEST / "journal.jsonl").touch(exist_ok=False)
            atomic(DEST / "latest.json", latest)
            atomic(ROOT / "runs/readout-receipt.json", latest)
        deadline = started + seconds if seconds is not None else None
        saved = start
        try:
            while can_advance(pos.cursor.update, target, deadline):
                last = min(target, next(k for k in ENDS if k > pos.cursor.update))
                cursor = pos.cursor.update
                start_pin = pin
                # Each explicit local invocation is scoped to the restored checkpoint and its requested limit.
                grant = dict(
                    request_scope(contract, cursor),
                    decision="authorize",
                    last=last,
                    resume_sha256=start_pin,
                    revision=revision,
                    requested_target=target,
                    seconds=seconds,
                    automatic_retries=False,
                    paid_compute=False,
                    decisions=policy.issued()["owner_decisions"],
                )
                policy.bounds(grant, cursor, "resume", start_pin)
                req = DEST / "requests" / (digest(grant) + ".json")
                atomic(req, grant)
                request_hash = sha(req)

                def guard():
                    strict(contract)
                    check_request(req, request_hash, contract, cursor, start_pin, grant)
                    check(
                        not (DEST / "STOP").exists()
                        and not (DEST / "failure.json").exists()
                        and revision == pilot.revision()
                        and contract_for(args, old, specification(pilot_readout.stack(args.ck))) == contract,
                        "Run stopped or request changed",
                    )

                while can_advance(pos.cursor.update, last, deadline):
                    guard()
                    pos = step(runtime, corpus, pos, contract, guard, trace)
                    u = pos.cursor.update
                    if u == last or u in REVIEWS or u + 1 in REVIEWS or u - saved >= 10:
                        pin = publish(runtime, pos, contract, pin)
                        saved = u
            if pos.cursor.update > saved:
                pin = publish(runtime, pos, contract, pin)
            return head()
        except Exception as exc:
            atomic(
                DEST / "failure.json",
                dict(last_committed=pos.cursor.update, last_saved=saved, error=type(exc).__name__),
            )
            raise


if __name__ == "__main__":
    isolated()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--to", type=int)
    mode.add_argument("--updates", type=int)
    mode.add_argument("--minutes", type=float)
    mode.add_argument("--hours", type=float)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--status", action="store_true")
    parser.add_argument("--ck", type=Path, default=ROOT / "checkpoints/unified_readout/initial.pt")
    parser.add_argument("--tokenizer", type=Path, default=Path("G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json"))
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.image is None:
        args.image = Path(read(SOURCE / "contract.json")["directory"])
    if args.preflight:
        preflight(args)
    elif args.status:
        print(head())
    else:
        print(session(args))
