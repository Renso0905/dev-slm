"""Strict frozen run through the first real monitor, with a torn next event. No launch mode."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import torch

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from dev_slm.data.development_sources import sha
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import digest, initial
from training5r.checkpoint import resume, save
from training5r.integrated import stage
from training5r.ledger import TRACE, empty, record_event, validate
from training5r.recovery import replay_events

from .contract import binding, identity, isolated, read


def strict(contract):
    rule = contract["deterministic"]
    check(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == rule["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        and torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and torch.backends.cudnn.deterministic
        and not torch.backends.cudnn.benchmark
        and rule["preferred_width"] == contract["width"] == 8,
        "Wrong deterministic runtime",
    )


def frozen(runtime):
    model, opt, ema, _ = runtime
    check(
        not model.training
        and not opt.adamw.state
        and not opt.muon.state
        and not ema.shadow
        and not ema.num_updates
        and all(p.grad is None and not p.requires_grad for p in model.parameters())
        and rt._fingerprint(model) == rt.TENSORS,
        "Frozen boundary violated",
    )


def restore_model(ck):
    runtime = rt.setup(ck, "cuda")
    runtime[0].requires_grad_(False)
    frozen(runtime)
    return runtime


def matched(row, expected):
    validate(row)
    check(digest(row) == digest(expected), "Delivered row differs from pinned trace")


def attempt(action, exception):
    try:
        action()
    except exception:
        return True
    raise ValueError("Invalid operation accepted")


def rehearsal(corpus, ck, rows, contract, root):
    check(
        corpus.monitor == contract["monitor"]
        and corpus.allocation.fingerprint == contract["allocation"]
        and corpus.base.review_only
        and not corpus.base.approval
        and len(rows) == 3052
        and digest(rows) == TRACE,
        "Inputs",
    )
    denials = {
        k: attempt(f, PermissionError)
        for k, f in (
            ("corpus_identity", corpus.base.identity),
            ("allocator_identity", corpus.identity),
            ("review_identity", identity),
        )
    }
    telemetry.start(root, "simulation")
    runtime = restore_model(ck)
    torch.cuda.reset_peak_memory_stats()
    state = initial()
    cursor = Cursor()
    totals = empty()
    measured = []
    start = perf_counter()

    def preview(machine, s, c):
        strict(contract)
        frozen(machine)
        new, nxt, row, val, health, _ = stage(corpus, machine, s, c, contract["width"])
        matched(row, rows[s["update"]])
        check((val is not None) == (new["update"] == 31), "Misplaced validation")
        if val is not None:
            telemetry.require_monitor(val, contract["monitor"])
        strict(contract)
        frozen(machine)
        return new, nxt, row, val, {k: v for k, v in health.items() if k != "seconds"}

    for u in range(1, 32):
        new, nxt, row, val, health = preview(runtime, state, cursor)
        totals = record_event(root, new, nxt, totals, row, contract["monitor"], val)
        state, cursor = new, nxt
        measured.append(health)
        print("frozen", u, health["loss"], flush=True)
    check(
        totals["observations"] == 1
        and min(totals["windows"].values()) > 0
        and totals["stats"]["physical"] == 31 * 32768,
        "Missing source or monitor",
    )
    # The rehearsal advances only the schedule clock on the empty optimizer.
    runtime[1].set_lr_multiplier(runtime[3].lr_multiplier(30))
    data, pair = corpus.snapshot(state, cursor)
    counters = dict(
        update=31, weights=rt.TENSORS, slots={}, snapshot=data, pair=pair, totals=totals, losses=digest(measured)
    )
    pin = save(root, runtime, state, counters, contract)
    ahead = preview(runtime, state, cursor)
    del runtime

    def verify(s, c):
        restored = corpus.resume(s, c["snapshot"], c["pair"])
        check(
            c == counters
            and restored == cursor
            and s == state
            and replay_events(root, contract["monitor"], rows, s, restored) == c["totals"],
            "Invalid paired restore",
        )

    runtime = restore_model(ck)

    def recover(meta=contract, address=pin):
        return resume(root, runtime, meta, address, verify)

    denials["wrong_pin"] = attempt(lambda: recover(address="0" * 64), ValueError)
    for k, value in (("width", 4), ("allocation", "drift"), ("benchmark", "drift"), ("training_authorized", True)):
        denials[k] = attempt(lambda: recover(meta=dict(contract, **{k: value})), ValueError)
    denials["cursor"] = attempt(lambda: corpus.resume(state, dict(data, cursor=Cursor(31).record()), pair), ValueError)
    denials["partial_monitor"] = attempt(
        lambda: telemetry.require_monitor(dict(val, validation_targets=1), contract["monitor"]), ValueError
    )
    denials["swapped_monitor"] = attempt(
        lambda: telemetry.require_monitor(dict(val, monitor="other"), contract["monitor"]), ValueError
    )
    targets = dict(row["targets"])
    targets["english"] -= 1
    targets["dialogue"] += 1
    denials["target_transfer"] = attempt(lambda: matched(dict(row, targets=targets), rows[30]), ValueError)
    event_path = root / "events.jsonl"
    committed = event_path.read_bytes()
    event_path.write_bytes(committed.replace(b'"physical": 32768', b'"physical": 32767', 1))
    denials["journal"] = attempt(recover, ValueError)
    frozen(runtime)
    event_path.write_bytes(committed + b'{"update":32')
    (root / "pending.tmp").write_bytes(b"torn")
    s, c = recover()
    restored = corpus.resume(s, c["snapshot"], c["pair"])
    repeated = preview(runtime, s, restored)
    check(ahead == repeated and event_path.read_bytes() == committed and s["update"] == 31, "Replay drift")
    frozen(runtime)
    check(sha(ck) == rt.INITIAL and binding() == contract, "End identity")
    return dict(
        binding=digest(contract),
        phase6="hold",
        training_authorized=False,
        optimizer_steps=0,
        weights=rt.TENSORS,
        controller=digest(s),
        cursor=digest(restored.record()),
        width=contract["width"],
        checkpoint=pin,
        checkpoint_bytes=(root / (pin + ".pt")).stat().st_size,
        monitor=val,
        committed=31,
        next_preview=32,
        next_identical=True,
        next_metrics=ahead[4],
        totals=totals,
        losses=measured,
        journal_sha256=sha(event_path),
        denials=denials,
        strict=True,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        peak_bytes=torch.cuda.max_memory_allocated(),
        elapsed=perf_counter() - start,
    )


def run(index, workshop, tok, ck, stream, out):
    isolated()
    contract = binding()
    check(not torch.cuda.is_initialized(), "Start a fresh process for deterministic settings")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    strict(contract)
    check(sha(ck) == rt.INITIAL and sha(tok) == contract["tokenizer"] and not out.exists(), "Assets or output")
    rows = read(stream)["rows"]
    corpus = Curriculum(index, workshop, tok)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        result = rehearsal(corpus, ck, rows, contract, Path(tmp))
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
    print(result["monitor"], result["denials"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("index", "workshop", "tok", "ck", "stream", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
