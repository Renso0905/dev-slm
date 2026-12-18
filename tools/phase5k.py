"""Offline design and coverage audit. No worlds, model, optimizer or release dispatch."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from dev_slm.data.worlds import DOMAINS
from dev_slm.eval.world_probes import DOSES, GOAL_EDITS, PRIMARY
from dev_slm.train import development as dev
from dev_slm.train.scenarios import CASES

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs/phase5k.json"
REPORT = ROOT / "reports/unified_2m_phase5k.json"
MAP = ROOT / "docs/PHASE5K_MAP.md"
BASE = ROOT / "reports/unified_2m_phase5j.json"
BASE_SHA = "3646bb9a317ba8caf598a8408bb293745bb5005550e0f387f52af190d0cae741"


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return json.loads(raw)


def contract(spec):
    pilot = dev.Pilot.load(ROOT / dev.DEFAULT)
    p, m, e, a = (spec[k] for k in ("pilot", "mastery", "evaluation", "acquisition"))
    if (
        spec["schema"] != "unified-2m-capabilities-5k.1"
        or spec["scope"] != "research_design_only"
        or spec["phase6"] != "hold"
        or spec["boundaries"]["replay_change"] != "proposal_only"
        or spec["boundaries"]["legacy"] != "read_only"
    ):
        raise ValueError("Design scope changed")
    if p != dict(
        tier=pilot.tier,
        seed=pilot.seed,
        trajectories=1,
        updates=dev.ENDS,
        positions=pilot.updates * pilot.windows * pilot.context,
    ):
        raise ValueError("Pilot drift")
    if m != dict(
        levels=3,
        families=64,
        names_percent=80,
        wording_percent=70,
        consecutive_eligible=2,
        retention_baseline=dev.RETENTION_N,
        screen=dev.SCREEN_N,
        maximum_drop_pp=5,
        scope="global",
    ):
        raise ValueError("Mastery drift")
    if a != dict(
        doses=list(DOSES), identifiable_from=2, mastery_doses=[8, 4, 2], sustained_action_percent=80, orders=2
    ):
        raise ValueError("Acquisition drift")
    if e != dict(
        metric="5i.1",
        domains=[d.noun for d in DOMAINS["development"]],
        development_per_domain=16,
        confirmation_per_domain=128,
        loops=8,
        searches=4,
        source_ids=96,
        emission_ids=16,
        operational=list(PRIMARY),
        supplied_edits=list(GOAL_EDITS),
        goals=2,
        macro_percent=70,
        worst_percent=60,
        paired_lower_bound_exclusive=0,
        bootstrap_draws=10000,
    ):
        raise ValueError("Evaluation drift")
    study = spec["external_information"]
    if (
        study["scope"] != "proposed_independent_study"
        or study["weights"] != "frozen"
        or study["facts"] != "randomized_after_freeze"
        or study["trained_navigation_evidence"] is not None
        or study["policies"] != ["fixed_library", "model_directed"]
        or set(study["hidden"]) != {"expected_response", "support_keys", "world_state", "solver_trace"}
    ):
        raise ValueError("External information study drift")
    conditions = {
        key: kind
        for kind, keys in {
            "answer": "local supplied search restored",
            "change": "goal fact rule",
            "preserve": "paraphrase irrelevant",
            "abstain": "no_source decoy conflict scope",
            "clarify": "missing",
            "justify": "explain",
        }.items()
        for key in keys.split()
    }
    rows = study["conditions"]
    if (
        len(rows) != len(conditions)
        or {r["id"]: r["behavior"] for r in rows} != conditions
        or any(not r["intervention"].strip() or not r["success"].strip() for r in rows)
    ):
        raise ValueError("Incomplete external evidence contrasts")
    facets = spec["facets"]
    if [row["id"] for row in facets] != [
        "communication",
        "information_need",
        "navigation",
        "relational_reasoning",
        "revision",
        "grounded_response",
        "generalization",
    ] or {s for f in facets for s in f["skills"]} != set(dev.SKILLS):
        raise ValueError("Missing capability or unknown skill")
    for facet in facets:
        if not facet["skills"] or not all(facet[k].strip() for k in ("aim", "contrast", "limit")):
            raise ValueError("Missing capability test or limitation")
    rows = spec["skills"]
    if [r["id"] for r in rows] != dev.SKILLS:
        raise ValueError("Incomplete or reordered skills")
    for i, r in enumerate(rows):
        deps = [dev.SKILLS[j] for j in dev.DEPS[i]]
        sources = [s for s, pool in zip(dev.SOURCES, dev.POOL, strict=True) if i in pool]
        if r["requires"] != deps or not set(deps) <= set(dev.SKILLS[:i]) or r["sources"] != sources:
            raise ValueError(f"Prerequisite or source drift for {r['id']}")
        if (
            len(r["levels"]) != 3
            or len(set(r["levels"])) != 3
            or not all(
                isinstance(v, str) and v.strip() and "|" not in v and "\n" not in v
                for v in [*r["levels"], r["experience"], r["contrast"], r["failure"], r["ability"]]
            )
        ):
            raise ValueError(f"Incomplete capability for {r['id']}")
    code = {
        f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted((ROOT / "dev_slm").rglob("*.py"))
    }
    return dict(spec=dev.digest(spec), pilot=pilot.identity, package=dev.digest(code), baseline=BASE_SHA)


def exposure(scenario):
    pilot = dev.Pilot()
    if (
        scenario["sources"] != list(pilot.sources.values())
        or scenario["reads"] != dev.MEM
        or scenario["positions"] != 100007936
    ):
        raise ValueError("Scenario budget drift")
    counts = {s: [0, 0, 0] for s in dev.SKILLS}
    used = Counter()
    for key, n in scenario["cells"].items():
        phase, source, skill, level, layout, memory, kind = key.split("/")
        i, d = int(skill), int(level)
        if (
            type(n) is not int
            or n <= 0
            or d not in range(3)
            or source not in dev.SOURCES
            or i not in dev.POOL[dev.SOURCES.index(source)]
            or layout not in ("causal_ntp", "prefix_lm")
            or phase not in "1 2 3 4 5".split()
            or memory not in ("0", "1")
        ):
            raise ValueError("Invalid delivered lesson")
        counts[dev.SKILLS[i]][d] += n
        used[source] += n
    if used != {s: pilot.sources[s] for s, pool in zip(dev.SOURCES, dev.POOL, strict=True) if pool} or any(
        sum(counts[s]) != scenario["skills"][str(i)] for i, s in enumerate(dev.SKILLS)
    ):
        raise ValueError("Incomplete scenario")
    return counts


def audit(spec, proof):
    pins = contract(spec)
    base = pinned(BASE, BASE_SHA)
    manifest = base["pins"]["manifest"]

    def read(name):
        file = name + ".json"
        return pinned(proof / file, base["evidence_files"][file])

    controls, teaching = read("controls"), read("teaching")
    if controls["release"] != manifest or teaching["release"] != manifest:
        raise ValueError("Mixed releases")
    cells = {f"{s}/{d}" for s in dev.SKILLS for d in range(3)}
    if set(controls["controls"]) != cells or set(teaching["lessons"]) != cells:
        raise ValueError("Missing skill cell")
    trials = 0
    for cell in cells:
        lesson = teaching["lessons"][cell]
        ref = controls["controls"][cell]["evidence"]
        coverage = ref["coverage"]
        if (
            lesson["causal_ntp"] != 32
            or lesson["prefix_lm"] != 32
            or ref["names"] != [64, 64]
            or ref["wording"] != [64, 64]
            or coverage["query_required"] != 128
            or coverage["evidence_required"] != 128
        ):
            raise ValueError(f"Missing controls for {cell}")
        trials += coverage["trials"]
    scenarios = {k: exposure(read("feedback/" + k)) for k in CASES}
    return dict(
        schema="phase5k-design-audit-v1",
        phase6="hold",
        trained_results=None,
        pins=pins,
        manifest=manifest,
        scripted_cells=len(cells),
        scripted_trials=trials,
        lesson_pairs=64 * len(cells),
        synthetic_windows=scenarios,
    )


def render(spec, report):
    cols = [
        "# Phase 5K capability map",
        "",
        "[Study design](PHASE5K.md) · [Specification](../configs/phase5k.json) · [Coverage "
        "audit](../reports/unified_2m_phase5k.json)",
        "",
        "## Developmental progression",
        "",
        "Each row follows the existing controller. Prerequisites govern promotion. Guided practice and "
        "stretch lessons may occur earlier. Levels describe the development probes. Source pools "
        "describe eligible training windows.",
        "",
        "| Skill | Requires | Source pools | Level 0 | Level 1 | Level 2 |",
        "|---|---|---|---|---|---|",
    ]
    for r in spec["skills"]:
        cols.append(
            "| "
            + " | ".join([r["id"], ", ".join(r["requires"]) or "None", ", ".join(r["sources"]), *r["levels"]])
            + " |"
        )
    cols.extend(
        [
            "",
            "## What counts as evidence",
            "",
            "The experience column gives a design brief for 5L. Build the independent test from the "
            "behavioral requirement. Keep the test prompts and solutions out of the training generator.",
            "",
            "| Skill | Observable ability | Experience design | Decisive contrast | Failure to investigate |",
            "|---|---|---|---|---|",
        ]
    )
    for r in spec["skills"]:
        cols.append("| " + " | ".join(r[k] for k in ("id", "ability", "experience", "contrast", "failure")) + " |")
    cols.extend(
        [
            "",
            "## Where practice actually occurs in simulation",
            "",
            "Each entry counts delivered windows at levels 0 / 1 / 2 across 3,052 simulated updates. Each "
            "scenario allocates 61,528 skill windows. The other 36,136 windows carry English, dialogue and "
            "replay. A window can teach more than its assigned skill. Counts measure opportunities only.",
            "",
            "| Skill | No feedback | All passes | Stalled symbols | Regression |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for s in dev.SKILLS:
        values = [
            " / ".join(map(str, report["synthetic_windows"][case][s]))
            for case in ("none", "pass", "stalled", "regression")
        ]
        cols.append("| " + " | ".join([s, *values]) + " |")
    cols.extend(
        [
            "",
            "## What the system must do for a person",
            "",
            "| Capability | Contributing skills | Aim | Test design | Limit of present evidence |",
            "|---|---|---|---|---|",
        ]
    )
    for f in spec["facets"]:
        cols.append(
            "| "
            + " | ".join([f["id"].replace("_", " "), ", ".join(f["skills"]), f["aim"], f["contrast"], f["limit"]])
            + " |"
        )
    cols.extend(
        [
            "",
            "## External information study design",
            "",
            "Proposed tests for fresh facts assigned after freezing the model. These are requirements for future work.",
            "",
            "| Condition | Expected behavior | Intervention | Success |",
            "|---|---|---|---|",
        ]
    )
    for c in spec["external_information"]["conditions"]:
        cols.append(
            "| " + " | ".join(c[k].replace("_", " ") for k in ("id", "behavior", "intervention", "success")) + " |"
        )
    return "\n".join(cols) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, help="Reconcile with the local Phase 5J proof directory")
    parser.add_argument("--write", action="store_true", help="Refresh only the design report and generated map")
    args = parser.parse_args()
    if args.write and not args.proof:
        parser.error("--write requires --proof")
    spec = json.loads(SPEC.read_bytes())
    report = audit(spec, args.proof) if args.proof else json.loads(REPORT.read_bytes())
    if report["pins"] != contract(spec):
        raise ValueError("Stale design report")
    text = render(spec, report)
    if args.write:
        REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n")
        MAP.write_text(text, encoding="utf8", newline="\n")
    elif json.loads(REPORT.read_bytes()) != report or MAP.read_text(encoding="utf8") != text:
        raise ValueError("Design coverage or map changed")
    print("Design checks passed", report["pins"]["spec"], "Phase 6 hold")


if __name__ == "__main__":
    main()
