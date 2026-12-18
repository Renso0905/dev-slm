"""Replay pinned public logs and audit the final scoring protocol. No model or generation."""

import argparse
import json
from pathlib import Path
from statistics import median

from benchmark5o.score import balanced
from benchmark_v2.access import tokenizer
from benchmark_v2.record import INITIAL, ROOT, TENSORS, sha
from challenge5n.probes import require
from protocol5p.query import CASES

from . import crowd, limits, pressure
from .analysis import FINAL_PIN, design, rehearsal
from .capture import PIN, identity
from .challenge import controls
from .final import contract, recheck

REPORT = ROOT / "reports/unified_2m_phase5s.json"


def read(path):
    return json.loads(path.read_bytes())


def strip_times(obj):
    if isinstance(obj, dict):
        return {k: strip_times(v) for k, v in obj.items() if k != "elapsed_ms"}
    if isinstance(obj, list):
        return [strip_times(x) for x in obj]
    return obj


def replicated(root, first, second):
    a, b = (read(root / (name + ".json")) for name in (first, second))
    require(strip_times(a) == strip_times(b), "Non-repeatable " + first)
    return a


def retrieval(root):
    base = replicated(root, "pressure", "repeat")
    result = pressure.summarize(base)
    follow = replicated(root, "crowd", "crowd2")
    new = crowd.summarize(follow)
    require(new["unchanged"] == 436 and not new["unsupported"], "Visible panel changed")
    dates = limits.summary(replicated(root, "limits", "limits2"))
    final = replicated(root, "final", "final2")
    require(final["policy"] == FINAL_PIN and len(final["rows"]) == 512, "Wrong final set")
    for old, current in zip(base["rows"][:512], final["rows"], strict=True):
        require(
            (old["name"], old["key"]) == (current["name"], current["key"])
            and current["calls"] <= 4
            and current["tokens"] <= 96
            and current["reason"] == "complete"
            and current["missing"] == current["absent"] == 0,
            "Missed public coverage target",
        )
    for name in pressure.ORIGINAL:
        rows = [x for x in final["rows"] if x["name"] == name]
        linked = dict(
            turns=len(rows),
            supported=sum(r["reason"] == "complete" for r in rows),
            max_tokens=max(r["tokens"] for r in rows),
            max_calls=max(r["calls"] for r in rows),
            evictions=sum(r["evicted"] for r in rows),
            median_ms=round(median(r["elapsed_ms"] for r in rows), 3),
        )
        if name in CASES:
            linked.update(
                sixes=sum(all(x["reason"] == "complete" for x in rows[j : j + 6]) for j in range(0, 96, 6)),
                goal_pool_changes=sum(rows[j]["pack"] != rows[j + 2]["pack"] for j in range(0, 96, 6)),
            )
            require(linked["sixes"] == 16 and linked["goal_pool_changes"] == 0, "Unpaired intervention")
        result[name]["linked"] = linked
    require([result[k]["old"]["sixes"] for k in CASES] == [16, 6, 6, 4, 4], "Historical search drift")
    for name in pressure.NEW:
        a = [r for r in base["rows"] if r["name"] == name]
        b = [r for r in follow["rows"] if r["condition"] == name]
        for x, y in zip(a, b, strict=True):
            require(
                x["key"] == y["key"]
                and strip_times(x["old"]) == strip_times(y["old"])
                and strip_times(x["new"]) == strip_times(y["base"]),
                "Comparison drift",
            )
    return dict(
        public={k: v for k, v in result.items() if k in pressure.ORIGINAL},
        followup=new,
        dates=dates,
        paired_first_pass=len(base["rows"]),
        replicated_non_timing=True,
    )


def exposure(root):
    s = replicated(root, "exposure", "second")
    c = s["counts"]
    n = sum(v["units"] for v in c.values())
    size = sum(v["ids"] for v in c.values())
    require(n == 360575 and size == 111204185 and s["novelty_clearance"] is False, "Wrong inventory")
    require(not s["flags"] and not s["alerts"], "Review lexical exposure before accepting report")
    structure = s["structure"]
    require(
        structure["5j_worlds_train"]["consistent_loan_roles"] == 129
        and structure["5j_index_train"]["explicit_equality_gate"] >= 1,
        "Known practice missed",
    )
    return dict(
        manifests=s["manifests"],
        units=n,
        token_positions=size,
        public_units=s["unique_units"],
        public_spans=s["token_spans"],
        flags=s["flags"],
        possible=sum(s["possible"].values()),
        prior_loan_roles=structure["5j_worlds_train"]["consistent_loan_roles"],
        explicit_equality=structure["5j_index_train"]["explicit_equality_gate"],
        novelty_clearance=False,
    )


def compact(summary):
    values = summary["scores"]
    core = values["core"]
    values["core"] = {
        k: core[k]
        for k in (
            "families",
            "primary",
            "overall",
            "paired_sixes",
            "base_plus_edit",
            "completions",
            "appropriate_withholding",
            "withholding_trials",
            "conditions",
        )
    }
    return summary


def compare_controls(observations, entries, checks, tok, plan):
    """Only the prior reply may change the length-only shortcut on repair turns."""
    from benchmark5o.audit import plain
    from benchmark_v2.controls import blind

    a = checks["audit"]
    b = controls(entries, tok)
    require(set(plan["controls"]) == set(a["shortcuts"]) == set(b["shortcuts"]), "Control set")
    require(
        {k: v for k, v in a.items() if k != "shortcuts"} == {k: v for k, v in b.items() if k != "shortcuts"},
        "Changed interventions",
    )
    for key in plan["controls"]:
        if key != "length_only":
            require(a["shortcuts"][key] == b["shortcuts"][key], "Control drift")
    delta = changed = 0
    for (t, x), (_, y) in zip(observations, entries, strict=True):
        if x.prompt_ids == y.prompt_ids:
            continue
        require(t.variant == "restored" and x.view.history != y.view.history, "Unexpected prompt length change")
        px, py = plain(x.view), plain(y.view)
        require(px == py, "Repair evidence drift")
        records = (*px.records, *px.local)
        hits = [blind(records, d.prompt_ids).casefold() == t.expected.casefold() for d in (x, y)]
        changed += int(hits[0] != hits[1])
        delta += int(hits[1]) - int(hits[0])
    prior = a["shortcuts"]["length_only"]
    current = b["shortcuts"]["length_only"]
    require(current == prior | {"core_correct": prior["core_correct"] + delta}, "Length result drift")
    return dict(reference=prior, initial=current, changed_repair_credit=changed)


def report(root, tok_path, checkpoint, ref_pin, initial_pin):
    base, settings = contract()
    plan, _ = design()
    require(sha(checkpoint) == INITIAL, "Changed initial model")
    tok = tokenizer(tok_path)
    search = retrieval(root)
    screened = exposure(root)
    checks = read(root / "challenge.json")
    ref, observations, ref_marks = recheck(root / "reference", "reference", ref_pin, tok)
    zero, entries, marks = recheck(root / "initial", "initial", initial_pin, tok)
    require({k: ref[k] for k in checks["reference"]} == checks.pop("reference"), "Wrong reference review")
    require(ref["scores"]["qualified"] == 436 and ref["scores"]["core"]["primary"] == 16, "Invalid script")
    require(zero["ranked"]["scheduled"] == 192 and ref["ranked"] == {}, "Ranking denominator")
    for (t, a), (s, b) in zip(observations, entries, strict=True):
        require(
            t == s
            and (
                a == b
                if t.variant != "restored"
                else (a.visible, a.view.local, a.view.records) == (b.visible, b.view.local, b.view.records)
            ),
            "Changed assignment",
        )
    checks["length_by_history"] = compare_controls(observations, entries, checks, tok, plan)
    require(
        checks["mutations"]["unsupported_primary"] == 0
        and checks["mutations"]["deletions"] == 40
        and all(len(v) == 8 for v in checks["filters"].values()),
        "Incomplete adversarial audit",
    )
    # A separate integrity check on these fully supported public fixtures only.
    # Ordinary misses are retained in score.scores, independent of this admission check.
    for data, pairs, answers in ((ref, observations, ref_marks), (zero, entries, marks)):
        audit = balanced(pairs, answers)
        require(audit["quartets_and_anchor"] == data["scores"]["signals_and_anchor"], "Signal mismatch")
    design_summary = base["independent_design"]
    seconds = zero["cost"]["response_seconds"] / 436
    ranking = zero["cost"]["ranking_stage_seconds"] / 192
    hours = (seconds * design_summary["planned_total"] + ranking * design_summary["ranking"]) / 3600
    identities = identity("initial")
    files = (
        "pressure",
        "repeat",
        "crowd",
        "crowd2",
        "final",
        "final2",
        "limits",
        "limits2",
        "exposure",
        "second",
        "challenge",
    )
    return dict(
        schema=settings["schema"],
        issue=46,
        base=PIN,
        policy=FINAL_PIN,
        assignment=identities["assignment"],
        implementation={p.name: sha(p) for p in sorted((ROOT / "benchmark5s").glob("*.py"))},
        artifacts={k: sha(root / (k + ".json")) for k in files},
        phase6="hold",
        training_authorized=False,
        optimizer_steps=0,
        package=identities["package"],
        checkpoint=INITIAL,
        tensors=TENSORS,
        model_changed=False,
        reference=compact(ref),
        initial=compact(zero),
        challenge=checks,
        retrieval=search,
        exposure=screened,
        prospective_design=design_summary,
        analysis=rehearsal(),
        cost_projection=dict(hours=hours, hours_with_25pct_margin=hours * 1.25, approved_budget=None),
        disposition=dict(
            public_protocol="final",
            private_generation=False,
            reserved=False,
            independent_review="pending",
            benchmark_feedback=False,
            learner_navigation_claim=False,
            absolute_pass=None,
            trained_performance=None,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "tokenizer", "checkpoint"):
        p.add_argument(key, type=Path)
    p.add_argument("--reference")
    p.add_argument("--initial")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write:
        require(a.reference and a.initial, "Retain the two completion pins separately")
        pins = (a.reference, a.initial)
    else:
        old = read(REPORT)
        pins = (old["reference"]["log"], old["initial"]["log"])
    result = report(a.folder, a.tokenizer, a.checkpoint, *pins)
    if a.write:
        REPORT.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    require(read(REPORT) == result, "Tracked evidence drift")
    print("Verified", sha(REPORT), result["initial"]["scores"]["free"], result["cost_projection"])
