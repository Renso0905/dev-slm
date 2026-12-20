"""Compile matched arms and paired changes, resampling whole worlds across seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from .progress_v4110 import ARMS
from .report_v419 import check, check_counts
from .score_v419 import SECTIONS
from .score_v4110 import METRICS, STARTS, WORLDS, panels
from .study_v412 import SEEDS


def validate(panel, size):
    n = WORLDS * size
    if panel["answers"] != n:
        raise ValueError("Incorrect number of answers")
    raw, strict = panel["raw"], panel["worlds"]
    for scores, limit in ((raw, n), (strict, WORLDS)):
        check_counts(scores, METRICS, limit)
        if (
            not max(0, scores["first"] + scores["newline"] - limit)
            <= scores["strict"]
            <= min(scores["first"], scores["newline"])
        ):
            raise ValueError("Inconsistent termination")
    for name in METRICS:
        if not max(0, WORLDS - (n - raw[name])) <= strict[name] <= raw[name] // size:
            raise ValueError("Inconsistent grouping")
    indices = panel["passed"]
    if len(indices) != strict["strict"] or indices != sorted(set(indices)) or not set(indices) <= set(range(WORLDS)):
        raise ValueError("Inconsistent world IDs")


def paired(candidate, baseline):
    # Every seed reuses the same assignment set. Keep these outcomes together.
    delta = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    by_world = delta.mean(axis=0)
    samples = np.random.default_rng(60).choice(by_world, size=(10000, WORLDS)).mean(axis=1)
    return dict(
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        points=round(100 * by_world.mean(), 2),
        interval95=np.round(100 * np.quantile(samples, (0.025, 0.975)), 2).tolist(),
    )


def combine(out):
    ref = json.loads(Path("reports/bi_liquid_v419.json").read_text())
    sizes = {name: len(worlds[0]) for name, worlds in panels()}
    runs, replay = {}, {}
    for seed in SEEDS:
        row = ref["runs"][f"{seed}_v419"]
        matches = {}
        for name in SECTIONS:
            section = json.loads((out / f"{seed}.{name}").read_text())
            if (section["seed"], section["fingerprint"], section["section"]) != (seed, row["fingerprint"], name):
                raise ValueError("Mismatched replay")
            check(name, section["scores"])
            matches[name] = section["scores"] == row[name]
            if not matches[name]:
                raise ValueError(f"Original panel changed: {seed} {name}")
        replay[seed] = matches
        for arm in ARMS:
            result = json.loads((out / f"{seed}.{arm}.json").read_text())
            if (result["seed"], result["arm"], result["fingerprint"]) != (seed, arm, row["fingerprint"]):
                raise ValueError("Mismatched run")
            if result["panels"].keys() != sizes.keys():
                raise ValueError("Missing or unexpected panels")
            for name, size in sizes.items():
                validate(result["panels"][name], size)
            check_counts(result["multi"], ("first", "early_stop", "strict"), 12)
            runs[f"{seed}_{arm}"] = result

    totals = {}
    outcomes = {}
    for arm in ARMS:
        rows = [runs[f"{seed}_{arm}"] for seed in SEEDS]
        totals[arm] = {}
        for name in sizes:
            group = [r["panels"][name] for r in rows]
            outcomes[arm, name] = [[i in r["passed"] for i in range(WORLDS)] for r in group]
            totals[arm][name] = {
                level: {m: sum(r[level][m] for r in group) for m in METRICS} for level in ("raw", "worlds")
            }
        totals[arm]["multi"] = {k: sum(r["multi"][k] for r in rows) for k in rows[0]["multi"]}
    contrasts = {
        arm: {key: paired(outcomes["both", key], outcomes[arm, key]) for key in sizes} for arm in ARMS if arm != "both"
    }
    return dict(
        protocol="baca-v4110-1",
        reference="bi_liquid_v419.json",
        entries=ref["entries"]["v419"],
        starts=STARTS,
        worlds=WORLDS,
        assignments=sizes,
        seeds=SEEDS,
        replay_matches=replay,
        totals=totals,
        both_minus=contrasts,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    data = combine(args.out)
    print("Replayed", data["replay_matches"])
    for arm, group in data["totals"].items():
        print(arm, {k: v["worlds"]["strict"] for k, v in group.items() if k != "multi"}, group["multi"])
    with args.report.open("x") as f:
        f.write("{\n")
        for k, part in data.items():
            if k != "runs":
                f.write(f'  "{k}": {json.dumps(part, allow_nan=False)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in data["runs"].items()))
        f.write("\n  }\n}\n")
