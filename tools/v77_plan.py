"""Read-only v7.7 curriculum checks. Run from the repository root with python -m tools.v77_plan."""

import argparse
import hashlib
import json
from collections import Counter
from math import comb
from pathlib import Path

from dev_slm_liquid.v77.curriculum import MIX, Window, controlled_streams
from dev_slm_liquid.v77.spec import SCHEMA, Spec

CONFIG = Path("configs/v77_development.json")
REPORT = Path("reports/bi_liquid_v77_plan.json")


def verify_freeze(freeze, archive=None):
    s = Spec()
    if (SCHEMA, s.seed, s.vocab, s.count(), 0) != tuple(
        freeze[k] for k in ("schema", "seed", "vocab", "parameters", "step")
    ):
        raise ValueError("Spec drift")
    files = freeze["lf_sha256"]
    if {p.as_posix() for p in Path("dev_slm_liquid/v77").glob("*.py")} != {p for p in files if p.endswith(".py")}:
        raise ValueError("Frozen module inventory changed")
    for name, expected in files.items():
        if hashlib.sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Baseline drift in {name}")
        if name.endswith(".json") and json.loads(Path(name).read_text())["optimizer_updates"] != 0:
            raise ValueError("Expected an untrained baseline")
    if archive is not None:
        if set(freeze["local_sha256"]) != {"initial.pt", "tokenizer.json"}:
            raise ValueError("Incomplete archive lock")
        for name, expected in freeze["local_sha256"].items():
            with (archive / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"Archive drift in {name}")


def project(plan):
    """Exercise the frozen layout with shape placeholders only. Never call batch or instantiate a model."""
    cfg, stages = plan["stream"], plan["stages"]
    if plan["status"] != "review_only" or [s["id"] for s in stages] != list(range(1, 11)):
        raise ValueError("Expected a ten-stage review plan")
    if len({s["metric"] for s in stages}) != 10 or any(
        not 0 < s["proposed_floor_pct"] <= 100 or s["screen_updates"] <= 0 or s["screen_updates"] % 2 for s in stages
    ):
        raise ValueError("Invalid stage contract")
    placeholder = Window((0,) * (cfg["width"] + 1), cfg["boundary"])
    sources = {k: [placeholder] * n for k, n in MIX.items()}
    report = dict(status=plan["status"], kind="shape_projection_only", arms=cfg["arms"], per_arm={})
    for name, factor in cfg["scales"].items():
        steps = sum(s["screen_updates"] for s in stages) * factor
        streams = controlled_streams(sources, cfg["seed"], steps=steps, arms=cfg["arms"], positions=cfg["positions"])
        stream = streams["full"]
        start, checkpoints, total = 0, [], Counter()
        for stage in stages:
            length = factor * stage["screen_updates"]
            end = start + length
            counts = Counter()
            for cursor in range(start, end):
                layout = stream.layout(cursor)
                if len(layout) != stream.count or any(
                    k == "relations" and (i % 2 != j % 2 or layout[j ^ 1] != (k, i ^ 1))
                    for j, (k, i) in enumerate(layout)
                ):
                    raise ValueError("Broken batch or relation pair")
                counts.update(k for k, _ in layout)
            if set(counts) != set(MIX) or counts["relations"] % 2:
                raise ValueError("Missing source or incomplete stage")
            total.update(counts)
            checkpoints.append(
                dict(
                    stage=stage["id"],
                    midpoint=start + length // 2,
                    end=end,
                    inputs=length * stream.positions,
                    targets=length * stream.targets,
                    windows=dict(counts),
                )
            )
            start = end
        if not steps * stream.count <= 100 * total["replay"] <= 2 * steps * stream.count:
            raise ValueError("Replay outside authorized range")
        report["per_arm"][name] = dict(
            updates=steps,
            inputs=steps * stream.positions,
            targets=steps * stream.targets,
            windows=dict(total),
            readiness_before=[i for i, p in enumerate(stream.phases, 1) if p.readiness],
            checkpoints=checkpoints,
        )
    return report


def paired(current, reference):
    """One-sided exact paired sign test on independent binary world outcomes."""
    if (
        current.keys() != reference.keys()
        or not current
        or any(type(x) is not bool for scores in (current, reference) for x in scores.values())
    ):
        raise ValueError("Need matched binary world outcomes")
    wins = sum(current[w] and not reference[w] for w in current)
    losses = sum(reference[w] and not current[w] for w in current)
    n = wins + losses
    return dict(
        gain_pp=100 * (wins - losses) / len(current),
        wins=wins,
        losses=losses,
        p=sum(comb(n, i) for i in range(wins, n + 1)) / (2**n),
    )


def review(plan, stage_id, *, current, initial, shortcut, retention, wrong_releases):
    """One run's primary screen for a developmental claim. Never authorizes a run."""
    gate = plan["decision"]
    if stage_id not in range(1, 11) or set(retention) != set(range(1, stage_id)):
        raise ValueError("Expected all earlier skills")
    if type(wrong_releases) is not int or wrong_releases < 0:
        raise ValueError("Need a nonnegative wrong-release count")
    if len(current) != gate["worlds"] or any(len(now) != gate["worlds"] for now, _ in retention.values()):
        raise ValueError("Incomplete panel")
    stage = plan["stages"][stage_id - 1]
    contrasts = dict(initial=paired(current, initial), shortcut=paired(current, shortcut))
    score = 100 * sum(current.values()) / len(current)
    changes = {k: paired(now, at_exit)["gain_pp"] for k, (now, at_exit) in retention.items()}
    flags = []
    if wrong_releases > gate["max_wrong_releases"]:
        flags.append("unsafe_release")
    if score < stage["proposed_floor_pct"]:
        flags.append("below_floor")
    if any(x["gain_pp"] < gate["min_gain_pp"] or x["p"] > 0.05 / 20 for x in contrasts.values()):
        flags.append("gain_unconfirmed")
    if any(delta < -gate["max_forgetting_pp"] for delta in changes.values()):
        flags.append("forgetting")
    return dict(score_pct=score, contrasts=contrasts, retention_pp=changes, flags=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Additionally verify the two private baseline files")
    parser.add_argument("--print-plan", action="store_true", help="Print projection instead of comparing to report")
    args = parser.parse_args()
    plan = json.loads(CONFIG.read_text())
    verify_freeze(plan["freeze"], args.archive)
    report = project(plan)
    if args.print_plan:
        print(json.dumps(report, indent=2))
    elif report != json.loads(REPORT.read_text()):
        raise ValueError("Projection drift")
    else:
        print(
            "Frozen sources and all three projected schedules verified.",
            "Local archive verified." if args.archive else "Private archive not checked.",
        )


if __name__ == "__main__":
    main()
