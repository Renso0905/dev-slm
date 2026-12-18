"""Common review identity for the integrated stack. Never a pilot identity."""

import json
import sys
from pathlib import Path

from curriculum5q.allocation import ROOT, check
from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.train.development import Pilot, digest
from dev_slm.train.development_runtime import INITIAL, TENSORS
from training5r.ledger import TRACE
from training5r.stream import NAMES

CONFIG = ROOT / "configs/phase5t_review.json"
PIN = "d5a6c71586fab9764a4d9b5ef88c878882aa5f8e72c601cc80bd17dd757efe7e"


def isolated():
    check(
        "entailment_lab" in sys.modules
        and sys.modules["entailment_lab"] is None
        and Path(getattr(sys.modules.get("sitecustomize"), "__file__", "")).resolve()
        == (ROOT / "tests/isolated5i/sitecustomize.py").resolve(),
        "Start with the repository isolation guard",
    )


def read(path):
    return json.loads(path.read_bytes())


def code(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*.py"))}


def spec():
    check(sha(CONFIG) == PIN, "Changed 5T policy")
    data = read(CONFIG)
    for name, pin in data["pins"].items():
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and sha(path) == pin, f"Changed {name}")
    return data


def reports():
    return [read(ROOT / f"reports/unified_2m_phase5{k}.json") for k in "pqrs"]


def reconcile(settings, p, q, r, s):
    check(
        settings["phase6"] == "hold"
        and settings["review_only"] is True
        and all(settings[k] is None for k in ("owner_authorization", "independent_approval", "release_identity"))
        and all(settings[k] is False for k in ("training_authorized", "private_generation", "reservation"))
        and settings["optimizer_steps"] == 0
        and settings["controller_feedback"] == "development_only",
        "Not a held technical review",
    )
    previous = p["verified"]
    m = q["manifest"]
    rehearsal = r["recovery"]["totals"]
    policy = read(ROOT / "configs/phase5r_rehearsal.json")
    allocator = read(ROOT / "configs/phase5q_allocation.json")
    plan = Pilot.load()
    check(
        plan.tier == q["model"] == r["architecture"] == policy["architecture"]
        and m["pilot"] == plan.identity == policy["pilot"] == allocator["pilot"]
        and previous["checkpoint"] == q["initial"] == r["initial"] == s["checkpoint"] == INITIAL
        and r["tensors"] == s["tensors"] == TENSORS
        and previous["tokenizer"] == TOKENIZER
        and q["package"] == r["package"] == s["package"],
        "Model or pilot drift",
    )
    check(
        m["corpus"] == previous["review_pins"]["manifest"] == allocator["corpus_sha256"]
        and m["workshop"] == previous["workshop"] == allocator["workshop_sha256"]
        and s["exposure"]["manifests"] == [m["corpus"], m["workshop"]]
        and previous["monitor"] == q["rehearsal"]["monitor"] == r["frozen"]["validation"]["monitor"],
        "Data or monitor drift",
    )
    counts = allocator["delivered_windows"]
    collapsed = counts.copy()
    collapsed["replay"] += collapsed.pop("workshop")
    check(
        counts == q["loader"]["sources"] == rehearsal["windows"]
        and collapsed == plan.sources
        and set(counts) == set(NAMES)
        and counts["replay"] == 977
        and counts["workshop"] == 976
        and rehearsal["stats"]["physical"] == plan.updates * plan.windows * plan.context == 100007936
        and sum(counts.values()) == 97664
        and r["trace"] == TRACE
        and rehearsal["heads"] == [q["accounting"]["total"][f"head{i}"] for i in range(1, 5)]
        and all(rehearsal["targets"][k] == q["loader"]["counts"][f"targets_8_{k}"] for k in NAMES),
        "Ten-source accounting drift",
    )
    check(
        m["training_authorized"] is False
        and m["review_only"] is True
        and p["approved_release"] is None
        and p["owner_grant"] is False
        and p["independent_release_review"] is False
        and r["training_authorized"] is False
        and r["readiness"]["live_training"] == "blocked"
        and r["real_optimizer_steps"] == q["optimizer_steps"] == s["optimizer_steps"] == 0
        and s["phase6"] == "hold"
        and s["training_authorized"] is False
        and s["disposition"]["benchmark_feedback"] is False
        and s["disposition"]["reserved"] is False
        and s["disposition"]["private_generation"] is False
        and s["disposition"]["trained_performance"] is None
        and s["disposition"]["absolute_pass"] is None,
        "Wrong permissions or benchmark boundary",
    )
    return dict(
        kind="delivery_only",
        phase6="hold",
        training_authorized=False,
        policy=PIN,
        package=q["package"],
        pilot=plan.identity,
        initial=INITIAL,
        tensors=TENSORS,
        tokenizer=TOKENIZER,
        corpus=m["corpus"],
        workshop=m["workshop"],
        allocation=m["allocation"],
        schedule=q["manifest_sha256"],
        monitor=previous["monitor"],
        trace=TRACE,
        width=settings["runtime"]["width"],
        deterministic=policy["runtime"],
        evaluation_plan=previous["review_pins"]["protocol"],
        benchmark=s["policy"],
        windows=counts,
    )


def binding():
    cfg = spec()
    p, q, r, s = reports()
    result = reconcile(cfg, p, q, r, s)
    package = {"dev_slm/" + k: v for k, v in code(ROOT / "dev_slm").items()}
    check(len(package) == 98 and digest(package) == result["package"], "Frozen package changed")
    for folder, report in (("curriculum5q", q), ("training5r", r), ("benchmark5s", s)):
        check(code(ROOT / folder) == report["implementation"], f"Unexpected {folder} implementation")
    return result


def identity():
    raise PermissionError("Phase 5T is a review only. No training release or owner authorization.")
