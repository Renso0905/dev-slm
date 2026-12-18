"""Recompute the 5P review packet. No function here returns a release or grant."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from challenge5n.probes import require
from dev_slm.train.development import digest

from . import analysis, evidence, pressure, query
from .evidence import CONFIG, ROOT, read, sha


def costs(spec, blueprint, timing, measured):
    plan = spec["plan"]
    a = spec["analysis"]
    n = a["domains"] * a["cells_per_domain"] * a["families_per_cell"]
    prior = blueprint["planned_counts"]
    require(
        n == prior["core_families"] == 512
        and plan["extra_per_family"] == 7
        and plan["extra_per_perspective"] == 1
        and not plan["include_optional_explanations"],
        "Different workload",
    )
    core = n * (20 + plan["extra_per_family"]) + n // 4 * plan["extra_per_perspective"]
    other = sum(prior[k + "_turns"] for k in ("foundation", "relational", "acquisition"))
    require(prior["core_turns"] + other == prior["automated_turns"], "Blueprint mismatch")
    total = core + other
    overhead = 1 + plan["planning_margin_fraction"]
    # Keep the two-choice diagnostic on the 12 paired turns only.
    free = timing["response_seconds"] / 436
    ranking = timing["ranking_stage_seconds"] / 192

    def estimate(turns, per_turn):
        return (turns * per_turn + 12 * n * ranking) / 3600

    base = estimate(total, free)
    conservative = estimate(total, timing["p95_seconds"]) * overhead
    groups = measured["by_condition"]
    surcharge = (
        max(
            0,
            groups["neutral_2048"]["timings"]["end_to_end_ms"]["median"]
            - groups["original"]["timings"]["end_to_end_ms"]["median"],
        )
        / 1000
    )
    # Alternative intentionally charges the measured setup delta on every non-local core turn.
    large = (base + (core - n) * surcharge / 3600) * overhead
    return dict(
        planning_only=True,
        core_families=n,
        original_automated=prior["automated_turns"],
        core_turns=core,
        other_automated=other,
        automated_total=total,
        ranking_diagnostics=n * 12,
        optional_explanations_excluded=prior["optional_explanation_turns"],
        mean_seconds_per_answer=free,
        mean_seconds_per_ranking=ranking,
        core_hours=estimate(core, free),
        total_hours=base,
        with_margin_hours=base * overhead,
        p95_rate_with_margin_hours=conservative,
        large_catalog_with_margin_hours=large,
        proposed_hours=plan["proposed_gpu_hours"],
        approved_hours=None,
        fits_nominal_envelope=conservative <= plan["proposed_gpu_hours"],
        fits_large_scenario=large <= plan["proposed_gpu_hours"],
    )


def repeatable(data):
    return {
        k: [{name: value for name, value in row.items() if name not in ("read_ms", "end_to_end_ms")} for row in rows]
        for k, rows in data["measurements"].items()
    }


def experiments(root):
    a, b = (read(p / "pressure.json") for p in (root, root / "check"))
    x, y = (read(p / "comparison.json") for p in (root, root / "check"))
    first, second = pressure.summarize(a), pressure.summarize(b)
    require(repeatable(a) == repeatable(b) and x == y, "Non-timing replay mismatch")
    comparison = query.summarize(x, a)
    require(comparison == query.summarize(y, b), "Comparison drift")
    return dict(
        primary=first,
        repeat=second,
        alternatives=comparison,
        official_policy_changed=False,
        stable_except_timing=True,
        comparison_reads=len(x["rows"]),
        investigated_loss=any(z["fixed"]["supported_sixes"] < 16 for z in comparison.values()),
    )


def controls(spec, blueprint):
    a = spec["analysis"]
    require(
        a["controls"] == blueprint["analysis"]["shortcuts"] + ["position", "headers_only"]
        and a["control_count"] == len(set(a["controls"])) == 14,
        "Shortcut omission",
    )
    require(
        a["raw_shortcut_gap_lower_bound_strictly_above"] == 0
        and a["absolute_pass"] is None
        and a["allow_unfamiliar_claim"] is False
        and a["weights"] == "equal_domain"
        and a["selection"] == "max_macro_over_controls_per_draw",
        "Unapproved scoring policy",
    )
    require(
        spec["technical_checks"]["fixed_miss"] == "retain_as_unsupported_failure"
        and spec["policy"] == "5O_fixed_library"
        and spec["recommendations"]["pilot_use"] is False,
        "Rule drift",
    )
    checks = spec["technical_checks"]
    require(
        all(
            type(checks[k]) is int and checks[k] == 0
            for k in (
                "incomplete_trials",
                "exposure_breaches",
                "oracle_disagreements",
                "loss_of_scope_isolation",
                "public_sets_per_shortcut",
                "header_only_pair_successes",
            )
        ),
        "Weakened checks",
    )


def make(root, workspace):
    require(sys.modules.get("entailment_lab", True) is None, "Isolation guard missing")
    spec = read(CONFIG)
    evidence.check_boundary(spec)
    schema = read(ROOT / "configs/phase5m_blueprint.json")
    controls(spec, schema)
    j = workspace / "dev-slm-5j/runs/corpus_5j"
    artifacts = evidence.verify(
        root,
        j,
        workspace / "dev-slm-5l/runs/workshop_5l",
        workspace / "dev-slm-5h/runs",
        workspace / "dev-slm/checkpoints/unified_2m/initial.pt",
        workspace / "dev-slm/shards/dev500m_v3_v8k/tokenizer.json",
    )
    public = read(ROOT / "reports/unified_2m_phase5o.json")
    j_report = read(ROOT / "reports/unified_2m_phase5j.json")
    workshop = read(ROOT / "reports/unified_2m_phase5l.json")
    cal = read(j.parent / "proof/calibration.json")
    trial = experiments(root)
    budget = costs(spec, schema, public["initial"]["all_timing"], trial["primary"])
    num = analysis.simulate(spec["analysis"])
    paths = [
        "pressure.json",
        "comparison.json",
        "check/pressure.json",
        "check/comparison.json",
        "source/monitor.json",
        "source/packing.json",
        "source/accounting.json",
        "replay.log",
        "capabilities.log",
        "workshop.log",
        "forward.log",
    ]
    pins = dict(
        protocol=sha(CONFIG),
        code={f.name: sha(f) for f in sorted((ROOT / "protocol5p").glob("*.py"))},
        supporting={k: sha(root / k) for k in paths},
        review_inputs=spec["pins"],
    )
    return dict(
        schema="5p-review-evidence.1",
        issue=46,
        phase6="hold",
        optimizer_steps=0,
        training_authorized=False,
        independent_release_review=False,
        owner_grant=False,
        approved_release=None,
        private_assignments_created=0,
        protocol_lock=False,
        research_role=spec["role"],
        disposition="public_rehearsal_reproduced_search_scope_and_release_review_open",
        candidate_pins=pins,
        review_fingerprint=digest(pins),
        verified=artifacts,
        open_decisions=spec["open_decisions"],
        exposure=dict(
            confirmed_practice=public["exposure"]["structures"]["5j_worlds_train"],
            unresolved_candidates=public["exposure"]["possible_texts"],
            unfamiliar_claim=None,
            current_replay_windows=j_report["replay"]["windows"],
            training_groups=j_report["replay"]["eligible"],
            group_repetitions=j_report["replay"]["range"],
            intraverbal=j_report["replay"]["suites"]["intraverbal"],
            alternative_one_percent_windows=(j_report["accounting"]["windows"] + 99) // 100,
            workshop=workshop["catalog"]["splits"],
            integration="offline_only",
        ),
        retention=dict(
            staged_baseline=cal["baseline"],
            screen=cal["screen"],
            policy_change=False,
            simulated_at_five_pp=cal["pressure_at_95"]["5"]["staged"],
        ),
        public_baseline=dict(
            script=public["reference"]["complete_design"],
            initial=public["initial"]["complete_design"],
            ranked=public["initial"]["ranked"],
            trained_result=None,
        ),
        stress=trial,
        workload=budget,
        proposed_analysis=num,
        software=dict(numpy=np.__version__, python=sys.version.split()[0]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workspace", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    computed = make(args.root, args.workspace)
    raw = (json.dumps(computed, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    output = args.root / "review.json"
    if args.write:
        with output.open("xb") as f:
            f.write(raw)
    require(output.read_bytes() == raw, "Recomputed evidence differs")
    print("Verified", sha(output), computed["disposition"])
