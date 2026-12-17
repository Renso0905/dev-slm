"""Bind aggregate local evidence to one candidate without issuing a review or a grant."""

import argparse
import json
from pathlib import Path
from statistics import mean

from dev_slm.data import replay5j
from dev_slm.data.corpus import sha, verify_files, verify_inventory
from dev_slm.data.freeze import coverage
from dev_slm.data.phase5b import PARENT
from dev_slm.data.scorecard import check_refinement
from dev_slm.train.development import MEM, SKILLS, Pilot, atomic
from dev_slm.train.scenarios import CASES


def read(path):
    return json.loads(path.read_bytes())


def summarize(index, proof, parent):
    index = index.resolve()
    release = read(index / "manifest.json")
    verify_files(index, release)
    review_only = release["schema"] == replay5j.REVIEW
    ancestor = replay5j.PARENT if review_only else PARENT
    pins = read(proof / "pins.json")
    m = sha(index / "manifest.json")
    if (
        pins != {k: release[k] for k in ("protocol", "criteria", "refinement")} | dict(manifest=m)
        or release["parent"] != ancestor
        or sha(parent / "manifest.json") != ancestor
        or release["training"]
        or list(index.rglob("*.used"))
    ):
        raise ValueError("Release mismatch")
    prior = read(parent / "manifest.json")
    same = [p for p in prior["files"] if p.startswith(("sources/", "index/"))]
    if any(release["files"][p] != prior["files"][p] for p in same):
        raise ValueError("Unreviewed source changes")
    from dev_slm.data.forward_replay import filtered
    from dev_slm.tokenizer import DevelopmentalTokenizer

    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    if not review_only and filtered(parent / "replay/forward.json", tok) != read(index / "replay/forward.json"):
        raise ValueError("Replay outside quarantine plan")
    replay_report = verify_inventory(index, tok, release)
    events = read(index / "audit/events.json")
    t = events["totals"]
    coverage(events, read(Path("configs/phase5b.json"))["thresholds"])
    c = read(Path("configs/phase5c.json"))
    reports = {name: read(proof / (name + ".json")) for name in ("scorecard", "frozen", "live", "accounting")}
    for r in reports.values():
        if r.get("release", r.get("manifest")) != m:
            raise ValueError("Wrong report")
    h = reports["scorecard"]["heuristics"]
    check_refinement(h, t, c)
    counts = reports["live"]["counts"]
    accounted = reports["accounting"]["overall"]
    if (
        any(counts[k] != accounted[k] for k in ("padding", "head1", "head2", "head3", "head4"))
        or events["rejected"]
        or counts["dependent"] != counts["supported"]
        or counts["dependent"] != t["dependent_events"]
        or counts["physical"] != 100007936
        or counts["checked4"] != 24416
        or counts["batches8"] != 12208
        or counts["enabled"] != sum(MEM)
        or read(index / "audit/cross.json")["flags"]
    ):
        raise ValueError("Accounting failure")
    ready = read(proof / "readiness/readiness.json")
    checks = {entry["id"]: entry for entry in ready["checks"]}
    if (
        checks["candidate_index"]["evidence"]["sha256"] != m
        or ready["real_optimizer_steps"]
        or any(
            v["status"] != "pass"
            for k, v in checks.items()
            if k not in {"authorization", "optimizer_capacity", "provenance"}
        )
    ):
        raise ValueError("Pending software or hardware checks")
    frozen = reports["frozen"]
    if frozen["updates"] or frozen["reader"]["status"] != "fixture" or frozen["reader"]["release"] != m:
        raise ValueError("Invalid frozen fixture")
    contrast = {}
    for width in (4, 8):
        rows = [r for r in frozen["contrast"] if r["width"] == width]
        n = counts[f"with_positive{width}"]
        active = [counts[f"phase_{p}_batches_{width}"] for p in range(1, 6)]
        if (
            n < c[f"info_batches_{width}"]
            or n != sum(active)
            or min(active) < 2
            or any(sum(r["phase"] == p for r in rows) != 2 for p in range(1, 6))
            or any(not (r["delta"] > 0 and abs(r["delta"] - r["expected"]) <= 1e-4) for r in rows)
        ):
            raise ValueError("Missing contrastive evidence")
        contrast[width] = dict(
            eligible=n,
            total=97664 // width,
            by_phase=active,
            positives=counts["positives" if width == 8 else "positives4"],
            samples=len(rows),
            mean_delta=mean(r["delta"] for r in rows),
            mean_share=mean(r["weighted_share"] for r in rows),
        )
    simulations = {}
    for case in CASES:
        s = read(proof / "feedback" / (case + ".json"))
        if s["sources"] != list(Pilot().sources.values()) or s["reads"] != MEM or s["realized"]["stretch"] != 3076:
            raise ValueError("Feedback budget drift")
        simulations[case] = {k: s[k] for k in ("exposure", "realized", "levels", "resume")}
    a = simulations["none"]["exposure"]
    if (
        any(a[f"action_{i}"] != t[f"links_{i}"] for i in (1, 2, 3))
        or a["route_3"] != t["route_3"]
        or a["two_operators"] != t["two_operators"]
    ):
        raise ValueError("Planned lessons differ from rendered observations")
    matrix = read(proof / "matrix.json")
    if len(matrix["matrix"]) != 39:
        raise ValueError("Missing skill levels")
    mastery = read(proof / "controls.json")
    teaching = read(proof / "teaching.json")
    if (
        mastery["release"] != m
        or teaching["release"] != m
        or set(mastery["controls"]) != {f"{s}/{d}" for s in SKILLS for d in range(3)}
        or set(teaching["lessons"]) != set(mastery["controls"])
        or any(c[k] != 32 for c in teaching["lessons"].values() for k in ("prefix_lm", "causal_ntp"))
        or h["conflict_checked"] < 64
        or any(teaching["lessons"][f"{SKILLS[i]}/{d}"]["tab_changes"] != 128 for i in (7, 8) for d in range(3))
        or any(
            teaching["local"][k] < 64
            or max(teaching["local"].get(f"{k}_slot_{j}", 0) for j in range(5)) >= 0.65 * teaching["local"][k]
            for k in ("competing", "local_alias")
        )
        or teaching["conventions"]["two"] != t["two_operators"]
        or teaching["conventions"]["same"] != t["same_operator"]
        or teaching["conventions"]["equality_correct"] > 0.55 * t["two_operators"]
        or min(teaching["aliases"][k] for k in ("prefix_lm", "causal_ntp")) < 64
        or simulations["stalled"]["exposure"].get("recovery_0_0", 0) < 64
        or any(level != 2 for level in simulations["pass"]["levels"])
    ):
        raise ValueError("Incomplete Phase 5I proof")
    for key, pair in mastery["controls"].items():
        skill, level = key.split("/")
        i, d = SKILLS.index(skill), int(level)
        expected = {"evidence", "shortcut", "first", "last", "frequent", "abstain"}
        if i in (6, 7, 11) or (i == 9 and d > 0) or (i == 3 and d == 2):
            expected.add("reduced")
        omitted = {2: ("direct_rank", "alias_rank")[:d], 3: ("distance",) if d == 2 else (), 7: ("count",)}.get(i, ())
        omitted += {
            6: ("anchor_rank",),
            8: ("goal_rank",),
            9: ("room_rank",),
            10: ("site_rank",),
            11: ("bin_rank",),
        }.get(i, ())
        coverage_counts = pair["evidence"]["coverage"]
        if (
            coverage_counts["query_required"] != 128
            or coverage_counts["evidence_required"] != 128
            or i in (8, 9, 11)
            and coverage_counts[{8: "goal_use", 9: "bridge", 11: "containment"}[i] + "_packed_pairs"] != 512
        ):
            raise ValueError("Missing matched evidence or query contrasts")
        expected.update(omitted)
        for style in ("names", "wording"):
            if (
                pair["evidence"][style] != [64, 64]
                or set(pair) != expected
                or any(pair[name][style] != [0, 64] for name in omitted)
                or any(pair[name][style][1] != 64 or pair[name][style][0] >= 45 for name in pair if name != "evidence")
                or any(r["coverage"].get("unparsed", 0) for r in pair.values())
            ):
                raise ValueError("Mastery control regression")
    diagnostic = read(proof / "goal_use.json")
    calibration = read(proof / "calibration.json")
    if (
        diagnostic["release"] != m
        or diagnostic["reference"]["joint"] != 512
        or diagnostic["omitted"]["joint"]
        or diagnostic["length_only"]["joint"]
        or diagnostic["length_only"]["supported"] != 6144
        or diagnostic["reference"]["metric"] != "5i.1"
        or diagnostic["reference"]["supported"] != 6144
        or calibration["baseline"] != 1024
        or calibration["screen"] != 64
    ):
        raise ValueError("Missing 5I diagnostics")
    artifacts = {p.relative_to(proof).as_posix(): sha(p) for p in proof.rglob("*.json") if p.name != "decision.json"}
    return dict(
        schema="phase5j-review-evidence-v1" if review_only else "phase5i-evidence-v1",
        replay=replay_report,
        monitor=release["monitor"],
        pins=pins,
        parent=ancestor,
        implementation=checks["code"]["evidence"]["revision"],
        sources_unchanged=len(same),
        reports=artifacts,
        verdict=ready["verdict"],
        updates=0,
        contrast=contrast,
        exposure=t,
        teaching=teaching,
        controls=mastery["controls"],
        goal_use=diagnostic,
        calibration=calibration,
        language=reports["scorecard"]["language"],
        heuristics=h,
        adaptive_types=matrix["sampled_types"],
        simulations=simulations,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("index", "proof", "parent"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = summarize(**vars(args))
    atomic(args.proof / "decision.json", result)
    print(result["pins"], result["verdict"], result["contrast"])
