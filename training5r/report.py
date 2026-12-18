"""Read-only checks of local 5R evidence. Does not run a GPU workload or any optimizer."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from curriculum5q.allocation import ROOT, check
from curriculum5q.report import read
from dev_slm.data.development_sources import sha
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import SAVES, Pilot, digest
from dev_slm.train.optim import WSDSchedule
from dev_slm.train.scenarios import CASES

from .ledger import NAMES, TRACE, empty, reduce_row
from .recovery import INTERRUPTIONS
from .stream import PARENT, reference

CONFIG = ROOT / "configs/phase5r_rehearsal.json"
PIN = "f6f205ee8d9f609a9ef76187680f88e558c69ac143690d4a16071753dff26e36"
REPORT = ROOT / "reports/unified_2m_phase5r.json"


def policy():
    check(sha(CONFIG) == PIN, "Settings changed")
    cfg = read(CONFIG)
    check(
        cfg["phase6"] == "hold"
        and not cfg["training_authorized"]
        and cfg["release_identity"] is None
        and cfg["allocation_report_sha256"] == PARENT
        and cfg["pilot"] == Pilot().identity
        and cfg["initial_sha256"] == rt.INITIAL
        and cfg["architecture"] == Pilot().tier,
        "Identity drift",
    )
    return cfg


def validate_gpu(data, strict, cfg):
    count = 3 if strict else 4
    steps = data["steps"]
    check(
        data.get("strict", False) == strict
        and data["synthetic_steps"] == len(steps) == count
        and data["model_steps"] == 0
        and data["device"] == cfg["device"]
        and data["contract"]
        == dict(
            initial=rt.INITIAL, kind="synthetic_gpu", pilot=Pilot().identity, phase6="hold", training_authorized=False
        ),
        "GPU scope",
    )
    pilot = Pilot()
    schedule = WSDSchedule(pilot.updates, pilot.wsd[0], pilot.wsd[2], pilot.wsd[3])
    for j, r in enumerate(steps):
        check(
            (r["width"], r["update"]) == ((8, 1), (4, 2), (4, 2), (8, 3))[j]
            and r["ordinal"] == j + 1
            and r["loops"] == 8
            and r["slots"] == 112
            and r["lr"] == pilot.lr * schedule.lr_multiplier(r["update"] - 1)
            and r["physical"] == 32768
            and r["targets"] == 31880
            and r["hits"] > 0
            and r["positives"] == 8
            and 0 < r["clipped_norm"] <= pilot.clip + 1e-5
            and r["weights"] != rt.TENSORS
            and r["elapsed"] > 0
            and all(isfinite(x) for x in r.values() if isinstance(x, float)),
            "Synthetic step drift",
        )
    a, b = steps[1:3]
    replay = data["replay"]
    check(replay["loss_abs"] == abs(a["loss"] - b["loss"]), "Loss comparison")
    for key, field in (("weights", "weights"), ("optimizer", "moment_digest")):
        pair = replay[key]
        check(pair["exact"] == (a[field] == b[field]) == (pair["max_abs"] == 0), "Inconsistent replay result")
        if strict:
            check(pair["exact"] and pair["within_tolerance"] and replay["loss_abs"] == 0, "Strict recovery failed")
    peak = max(r["reserved"] for r in steps)
    check(
        data["allocation_headroom"] == data["free_before"] - peak > cfg["runtime"]["minimum_headroom_mib"] * 2**20,
        "Insufficient allocator margin",
    )
    fields = (
        "width update elapsed loss gradient_norm clipped_norm lr slots peak reserved moment_bytes weights moment_digest"
    ).split()
    return dict(
        replay=replay,
        checkpoint_bytes=data["checkpoint_bytes"],
        step_count=count,
        device=data["device"],
        torch=data["torch"],
        cuda=data["cuda"],
        partition=data["partition"],
        headroom_bytes=data["allocation_headroom"],
        write_seconds=data["write_seconds"],
        restore_seconds=data["restore_seconds"],
        steps=[{k: r[k] for k in fields} for r in steps],
    )


def report(folder, checkpoint):
    cfg = policy()
    ref = reference()
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / "dev_slm").rglob("*.py")}
    check(
        digest(code) == ref["package"]
        and sha(checkpoint) == rt.INITIAL
        and all(sha(ROOT / "curriculum5q" / name) == pin for name, pin in ref["implementation"].items()),
        "Package drift",
    )
    names = (
        "stream",
        "frozen",
        "integrated",
        "feedback",
        "recovery",
        "default",
        "strict",
        "disposable/capacity",
        "deterministic/capacity",
    )
    paths = [folder / (n + ".json") for n in names]
    stream, frozen, joined, feedback, rec, normal, strict, baseline, fixed = map(read, paths)
    check(
        all(obj["optimizer_steps"] == 0 for obj in (stream, frozen, joined, feedback, rec, normal, strict)),
        "Unexpected update",
    )
    check(
        stream["trace"] == TRACE == digest(stream["rows"])
        and stream["parent"] == PARENT
        and len(stream["rows"]) == 3052,
        "Untrusted delivery trace",
    )
    monitor = ref["rehearsal"]["monitor"]
    totals = empty()
    for row in stream["rows"]:
        v = None
        u = row["update"]
        if u in SAVES:
            v = dict(monitor=digest(monitor), validation_targets=monitor["targets"], vocabulary_loss=7 + (u % 7) / 10)
        totals = reduce_row(totals, row, v, monitor)
    check(
        rec["totals"] == totals
        and rec["restarts"] == sorted((set(SAVES) | set(INTERRUPTIONS)) - {0})
        and rec["contract"]["trace"] == TRACE
        and rec["contract"]["monitor"] == monitor
        and rec["ema_updates"] == 610
        and rec["synthetic_validation"]
        and totals["windows"] == ref["loader"]["sources"]
        and all(totals["targets"][k] == ref["loader"]["counts"]["targets_8_" + k] for k in NAMES),
        "Recovery totals",
    )
    val = frozen["validation"]
    check(
        val["monitor"] == monitor
        and val["targets"] == monitor["targets"]
        and 0 < val["loss"] < float("inf")
        and frozen["weights"] == joined["weights"] == rt.TENSORS
        and len(frozen["samples"]) == 15
        and joined["replayed"] == joined["discarded"] == 5
        and len(joined["history"]) == 7,
        "Frozen boundary",
    )
    early = empty()
    for i, r in enumerate(joined["history"]):
        check(
            all(r[k] == v for k, v in stream["rows"][i].items()) and r["frozen"]["targets"] == r["heads"][0],
            "End-to-end delivery mismatch",
        )
        early = reduce_row(early, r, None, monitor)
    check(early == joined["totals"] and min(early["windows"].values()) > 0, "Missing integrated source")
    check(
        set(feedback["paths"]) == set(CASES)
        and feedback["synthetic_feedback"]
        and all(
            data["choices"] == ref["paths"][case]["selection"] and len(data["samples"]) == 4
            for case, data in feedback["paths"].items()
        ),
        "Feedback path",
    )
    check(
        strict["strict"]
        and strict["exact"]
        and len(strict["runs"]) == 2
        and strict["runs"][0]["digest"] == strict["runs"][1]["digest"]
        and not normal["strict"],
        "Gradient replay",
    )
    gpu = validate_gpu(fixed, True, cfg)
    old = validate_gpu(baseline, False, cfg)
    cost = {}
    for width in (8, 4):
        t = mean(r["elapsed"] for r in gpu["steps"] if r["width"] == width)
        cost[str(width)] = dict(
            seconds_per_synthetic_step=t, positions_per_second=32768 / t, synthetic_compute_hours=t * 3052 / 3600
        )
    return dict(
        schema=cfg["schema"],
        phase6="hold",
        training_authorized=False,
        real_optimizer_steps=0,
        disposable_synthetic_steps=old["step_count"] + gpu["step_count"],
        architecture=cfg["architecture"],
        initial=rt.INITIAL,
        tensors=rt.TENSORS,
        package=digest(code),
        package_files=len(code),
        config=PIN,
        implementation={p.name: sha(p) for p in sorted((ROOT / "training5r").glob("*.py"))},
        parent=PARENT,
        artifacts={name: sha(p) for name, p in zip(names, paths, strict=True)},
        trace=TRACE,
        recovery=dict(
            restarts=rec["restarts"],
            interruptions=rec["interruptions"],
            totals=totals,
            synthetic_validation=True,
            ema_schedule_only=rec["ema_updates"],
            journal_bytes=rec["journal_bytes"],
            digest=rec["head"],
        ),
        frozen=dict(
            validation=val,
            samples=[r["update"] for r in frozen["samples"]],
            peak=max(r["peak"] for r in frozen["samples"]),
            integrated_updates=7,
            interrupted_at=5,
            windows=early["windows"],
        ),
        adaptive={
            k: dict(
                levels=v["levels"],
                promotions=len(v["changes"]),
                blocked_reviews=v["blocked"],
                recovery_practice=v["delivered"].get("recovery", 0),
                samples=v["samples"],
            )
            for k, v in feedback["paths"].items()
        },
        gradients=dict(default=normal, strict=strict),
        gpu=dict(default=old, strict=gpu),
        planning=dict(
            widths=cost,
            serial_loader_hours=sum(stream["seconds"]) / 3600,
            validation_hours=val["seconds"] * totals["observations"] / 3600,
            estimated_retained_bytes=sum(
                size for u, size in zip([0, *rec["restarts"]], rec["checkpoint_bytes"], strict=True) if u in SAVES
            )
            + totals["observations"] * (gpu["checkpoint_bytes"] - rec["checkpoint_bytes"][1])
            + rec["journal_bytes"],
            excludes=["skill reviews", "phase batteries", "independent assessments", "retries"],
        ),
        readiness=dict(
            held_integration="pass",
            disposable_capacity="pass",
            strict_synthetic_recovery="pass",
            live_training="blocked",
            data_review="pending",
            owner_release="absent",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = report(args.folder, args.checkpoint)
    if args.write:
        REPORT.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode())
    check(read(REPORT) == result, "Evidence differs from tracked report")
    print(sha(REPORT), result["planning"])
