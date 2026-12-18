"""Verify the held stack against local evidence. A successful exit only verifies the review packet."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from benchmark5s.report import report as benchmark
from curriculum5q.allocation import ROOT, Allocation, Cursor, check
from curriculum5q.report import report as curriculum
from dev_slm.data.development_sources import sha
from dev_slm.train import telemetry
from dev_slm.train.development import digest, initial
from dev_slm.train.scenarios import advance_plan
from training5r.ledger import NAMES, STATS, bind, empty, record_event
from training5r.report import report as rehearsal

from . import census
from .contract import binding, code, isolated, read, reports, spec

REPORT = ROOT / "reports/unified_2m_phase5t.json"
FILES = ("stream", "recovery", "feedback", "census", "boundary")
DENIALS = set(
    (
        "corpus_identity allocator_identity review_identity wrong_pin width allocation benchmark "
        "training_authorized cursor partial_monitor swapped_monitor target_transfer journal"
    ).split()
)


def verify_boundary(b, contract, rows):
    check(
        b["binding"] == digest(contract)
        and b["phase6"] == "hold"
        and b["training_authorized"] is False
        and b["optimizer_steps"] == 0
        and b["strict"] is True
        and b["weights"] == contract["tensors"]
        and b["width"] == contract["width"] == 8
        and b["committed"] == 31
        and b["next_preview"] == 32
        and b["next_identical"] is True
        and len(b["losses"]) == 31
        and set(b["denials"]) == DENIALS
        and all(x is True for x in b["denials"].values()),
        "Incomplete frozen test",
    )
    telemetry.require_monitor(b["monitor"], contract["monitor"])
    for row, health in zip(rows[:32], [*b["losses"], b["next_metrics"]], strict=True):
        check(
            health["physical"] == 32768
            and health["width"] == 8
            and health["targets"] == row["heads"][0]
            and 0 < health["loss"] < math.inf
            and all(math.isfinite(v) for k, v in health.items() if k != "eligible"),
            "Invalid forward measurement",
        )


def reconstruct(root, allocation, b, rows, monitor):
    telemetry.start(root, "simulation")
    state = initial()
    cursor = Cursor()
    totals = empty()

    # The event chain hashes insertion-ordered JSON bytes. Evidence files sort keys on disk.
    def ordered(record, keys):
        check(set(record) == set(keys), "Unexpected journal keys")
        return {k: record[k] for k in keys}

    measurement = ordered(b["monitor"], ("vocabulary_loss", "validation_targets", "monitor"))
    for original in rows[:31]:
        row = ordered(original, ("update", "plan", "ledger", "width", "windows", "targets", "heads", "stats"))
        for name, keys in (("windows", NAMES), ("targets", NAMES), ("stats", STATS)):
            row[name] = ordered(row[name], keys)
        plan = advance_plan(state, "none")
        after, extra = allocation.route(plan, cursor)
        bind(plan, extra, allocation.retained, row, cursor, after)
        totals = record_event(root, state, after, totals, row, monitor, measurement if row["update"] == 31 else None)
        cursor = after
    check(
        totals == b["totals"]
        and digest(state) == b["controller"]
        and digest(cursor.record()) == b["cursor"]
        and sha(root / "events.jsonl") == b["journal_sha256"],
        "Frozen journal drift",
    )


def compare_replays(folder, r):
    stream, rec, feedback = [read(folder / (name + ".json")) for name in FILES[:3]]
    original = read(r / "recovery.json")
    # Serialized storage sizes can vary between processes. All state and event digests must match.
    sizes = rec["checkpoint_bytes"]
    check(
        len(sizes) == len(original["checkpoint_bytes"])
        and all(type(n) is int and n > 0 for n in sizes)
        and digest(dict(original, checkpoint_bytes=sizes)) == digest(rec),
        "Recovery mismatch",
    )
    check(digest(feedback) == digest(read(r / "feedback.json")) and len(feedback["paths"]) == 7, "Feedback mismatch")
    old = read(r / "stream.json")
    check(
        stream["trace"] == old["trace"] == digest(stream["rows"])
        and stream["parent"] == old["parent"]
        and all(x["optimizer_steps"] == 0 for x in (stream, rec, feedback)),
        "Loader mismatch",
    )
    return stream["rows"], dict(
        restarts=len(rec["restarts"]),
        interrupted=len(rec["interruptions"]),
        synthetic_observations=rec["totals"]["observations"],
        synthetic_paths=sorted(feedback["paths"]),
        journal=rec["head"],
        totals=rec["totals"],
    )


def report(index, workshop, prior, historical, q, r, s, ck, tok, folder):
    isolated()
    settings = spec()
    contract = binding()
    p, alloc, training, public = reports()
    implementation = code(ROOT / "readiness5t")
    candidate = digest(dict(contract=contract, implementation=implementation))

    def inventory():
        return {k: sha(folder / (k + ".json")) for k in FILES}

    inputs = inventory()
    check(curriculum(index, workshop, tok, ck, q) == alloc, "Curriculum mismatch")
    check(rehearsal(r, ck) == training, "Training rehearsal mismatch")
    check(benchmark(s, tok, ck, public["reference"]["log"], public["initial"]["log"]) == public, "Benchmark mismatch")
    rows, recovered = compare_replays(folder, r)
    b = read(folder / "boundary.json")
    verify_boundary(b, contract, rows)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        census.run(index, workshop, prior, historical, q, r, ck, tok, root / "counts.json")
        check(sha(root / "counts.json") == inputs["census"], "Independent count mismatch")
        counts = read(root / "counts.json")["census"]
        check(all(counts[k] == recovered["totals"][k] for k in ("windows", "targets", "heads")), "Totals drift")
        reconstruct(root, Allocation(index, workshop), b, rows, contract["monitor"])
    check(
        contract == binding() and inputs == inventory() and implementation == code(ROOT / "readiness5t"),
        "Changed during audit",
    )
    measured = {
        k: v
        for k, v in b.items()
        if k not in ("totals", "losses", "next_metrics", "elapsed", "checkpoint", "peak_bytes")
    }
    measured.update(
        metrics=digest([*b["losses"], b["next_metrics"]]),
        previous_loss=training["frozen"]["validation"]["loss"],
        positions=b["totals"]["stats"]["physical"],
    )
    measured.pop("checkpoint_bytes")
    return dict(
        schema=settings["schema"],
        issue=46,
        parent=settings["parent"],
        phase6="hold",
        training_authorized=False,
        optimizer_steps=0,
        independent_approval=None,
        owner_authorization=None,
        release_identity=None,
        technical_review="pass",
        live_pilot="blocked",
        decisions=settings["decisions"],
        candidate_fingerprint=candidate,
        contract=contract,
        implementation=implementation,
        pins=settings["pins"],
        evidence=dict(
            files=inputs,
            fingerprint=digest([candidate, inputs]),
            elapsed_gpu_seconds=b["elapsed"],
            peak_allocated_bytes=b["peak_bytes"],
            temporary_checkpoint=b["checkpoint"],
        ),
        integration=dict(
            planned_sources=9,
            delivered_sources=10,
            launch_adapter=False,
            merged_release_verified=False,
            development_feedback_only=True,
            private_generation=False,
            reserved=False,
        ),
        census=counts,
        recovery=recovered,
        frozen=measured,
        prior_synthetic_steps=training["disposable_synthetic_steps"],
        provenance=dict(
            incident=p["verified"]["incident"],
            unit_request=p["verified"]["request"],
            review_pins=p["verified"]["review_pins"],
        ),
        benchmark=dict(
            role=settings["benchmark_role"],
            reference=public["reference"]["scores"]["free"],
            initial=public["initial"]["scores"]["free"],
            ranked=public["initial"]["ranked"],
            disposition=public["disposition"],
        ),
    )


def compare(result, submitted, replica=False):
    if replica:
        # Timing, temporary checkpoint serialization and raw run hashes belong to each evidence capture.
        result = dict(result, evidence=submitted["evidence"])
    check(digest(result) == digest(submitted), "Review packet mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "workshop", "prior", "historical", "q", "r", "s", "ck", "tok", "folder"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--replica", action="store_true")
    args = vars(parser.parse_args())
    write = args.pop("write")
    replica = args.pop("replica")
    result = report(**args)
    if write:
        REPORT.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    compare(result, read(REPORT), replica)
    print(
        "Verified",
        "replica" if replica else "submission",
        result["candidate_fingerprint"],
        result["evidence"]["fingerprint"],
    )
    print("Phase 6 HOLD. Training authorized = False.")
