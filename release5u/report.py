"""Read-only owner review packet. Verification never enters the training driver."""

import argparse
import json
from pathlib import Path

from curriculum5q.allocation import ROOT, check
from dev_slm.data.development_sources import sha
from dev_slm.train.development import REVIEWS, SAVES, digest, initial, ticket
from dev_slm.train.scenarios import advance_plan
from readiness5t.contract import code, isolated, read, reports
from readiness5t.report import REPORT as PARENT_REPORT
from training5r.ledger import TRACE, empty, reduce_row

from .activation import PIN
from .image import PARENT, inspect
from .policy import policy, scope

REPORT = ROOT / "reports/unified_2m_phase5u.json"
FILES = ("audit", "stream", "compiled", "challenge", "gpu")
DENIED = {"start", "resume", "finalize", "old_pin", "mode", "image", "width", "plan", "monitor", "journal"}


def reconstruct(stack, events, reference):
    """Derive expected chains from prior forward metrics and original controller decisions."""
    state = initial()
    simulation = frozen = ""
    measured = []
    totals = empty()
    for u, d in enumerate(events, 1):
        feedback = None
        if u in REVIEWS:
            feedback = dict(**ticket(dict(state, update=u), stack["tensors"]), results={}, retention={})
        plan = advance_plan(state, "none")
        row = d["row"]
        check(row["plan"] == digest(plan), "Controller mismatch")
        val = None
        if u in SAVES:
            val = dict(
                monitor=digest(stack["monitor"]),
                validation_targets=stack["monitor"]["targets"],
                vocabulary_loss=7 + (u % 7) / 10,
            )
        common = dict(delivery=d, battery=None, weights=stack["tensors"], feedback=feedback)
        health = dict(loss=7, physical=32768, loops=plan["loops"], width=8, targets=row["heads"][0])
        simulation = digest(
            dict(
                common,
                previous=simulation,
                contract=digest(dict(stack, mode="simulation")),
                validation=val,
                health=health,
            )
        )
        if u <= 32:
            h = reference["losses"][u - 1] if u <= 31 else reference["next_metrics"]
            values = {k: h[k] for k in health}
            check(dict(values, loss=7) == health, "Prior forward differs")
            actual = reference["monitor"] if u == 31 else None
            candidate = digest(
                dict(
                    common,
                    previous=frozen,
                    contract=digest(dict(stack, mode="frozen")),
                    validation=actual,
                    health=values,
                )
            )
            if u <= 31:
                measured.append(values)
                totals = reduce_row(totals, row, actual, stack["monitor"])
                frozen = candidate
    return simulation, dict(journal=frozen, next=candidate, totals=totals, health=digest(measured))


def verify_gpu(gpu, stack, facts, prior):
    check(
        gpu["contract"] == digest(dict(stack, mode="frozen"))
        and gpu["weights"] == stack["tensors"]
        and gpu["training_authorized"] is False
        and gpu["optimizer_steps"] == 0
        and gpu["identical"] is True
        and gpu["committed"] == 31
        and gpu["preview"] == 32
        and gpu["validation"] == prior["frozen"]["monitor"]
        and gpu["gpu"] == prior["frozen"]["device"]
        and gpu["torch"] == prior["frozen"]["torch"]
        and set(gpu["denied"]) == DENIED
        and all(v is True for v in gpu["denied"].values())
        and all(gpu[k] == v for k, v in facts.items()),
        "Frozen evidence mismatch",
    )


def check_scope(cfg):
    check(
        cfg["phase6"] == "hold"
        and cfg["training_authorized"] is False
        and cfg["release_sha256"] is cfg["review_sha256"] is None,
        "Not a held submission",
    )


def report(folder, prior, feedback):
    isolated()
    cfg = policy()
    check_scope(cfg)
    stack = scope()
    old = read(PARENT_REPORT)

    def inventory():
        return {k: sha(folder / (k + ".json")) for k in FILES}

    evidence = inventory()
    check(
        sha(prior / "boundary.json") == old["evidence"]["files"]["boundary"]
        and sha(feedback) == reports()[2]["artifacts"]["feedback"],
        "Prior evidence drift",
    )
    paths = read(feedback)["paths"]
    image = inspect(folder / "image", stack["image"])
    check(inspect(folder / "replica", stack["image"]) == image, "Build is not reproducible")
    events = read(folder / "stream.json")
    check(
        len(events) == 3052
        and evidence["stream"] == evidence["compiled"]
        and digest([e["row"] for e in events]) == TRACE,
        "Delivery mismatch",
    )
    challenge = read(folder / "challenge.json")
    sim, facts = reconstruct(stack, events, read(prior / "boundary.json"))
    gpu = read(folder / "gpu.json")
    verify_gpu(gpu, stack, facts, old)
    check(
        challenge["journal"] == sim
        and challenge["synthetic_measurements"] is True
        and challenge["optimizer_steps"] == 0
        and challenge["contract"] == digest(dict(stack, mode="simulation"))
        and challenge["totals"] == old["recovery"]["totals"]
        and challenge["restarts"] == [31, 305, 3052]
        and challenge["ema"] == 610
        and challenge["snapshots"] == 37
        and set(challenge["adaptive"]) == set(paths)
        and len(paths) == 7,
        "Simulation mismatch",
    )
    for key, result in challenge["adaptive"].items():
        check(
            result["samples"] == paths[key]["samples"]
            and result["choices"] == paths[key]["choices"]
            and result["families"] == reports()[1]["paths"][key]["observations"],
            "Adaptive sample drift",
        )
    audit = read(folder / "audit.json")
    check(
        audit["replay"]["review_request"] == old["provenance"]["unit_request"]
        and audit["replay"]["groups"] == dict(train=234, validation=9)
        and audit["replay"]["units"] == dict(train=1002, validation=47)
        and audit["split_family_conflicts"] == audit["cross_split_text_hashes"] == audit["optimizer_steps"] == 0
        and audit["external_suite_access"] is False
        and audit["rights"] == audit["semantic_overlap"] == "pending"
        and audit["token_ids"] == 31105598
        and audit["natural_documents"] == 106864,
        "Provenance coverage drift",
    )
    check(evidence == inventory() and scope() == stack, "Changed during verification")
    return dict(
        schema="unified-2m-phase5u.1",
        issue=46,
        policy=PIN,
        prior=PARENT,
        base=cfg["parent"],
        stack=stack,
        candidate=digest(stack),
        implementation=code(ROOT / "release5u"),
        evidence=evidence,
        technical_checks="pass",
        phase6="hold",
        training_authorized=False,
        optimizer_steps=0,
        issued_release=None,
        independent_review=None,
        owner_grant=None,
        merged_revision_verified=False,
        external_benchmark_access=False,
        private_generation=False,
        reservation=False,
        review_scope=cfg["review_scope"],
        owner_decisions=cfg["owner_decisions"],
        image_files=image["files"],
        replicas=2,
        trace=TRACE,
        provenance=audit,
        simulation=challenge,
        frozen=gpu,
        benchmark=old["benchmark"],
        incident=old["provenance"]["incident"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "prior", "feedback"):
        p.add_argument(k, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = report(args.folder, args.prior, args.feedback)
    if args.write:
        REPORT.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    check(read(REPORT) == result, "Tracked evidence mismatch")
    print("Verified", sha(REPORT), result["candidate"], "Phase 6 HOLD")
