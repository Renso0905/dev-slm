"""Pair language and frozen-reader results by seed and exact snapshot (#60)."""

import argparse
import json
import math
from pathlib import Path

from .bundle_v49 import ENTRIES, SEEDS
from .confirm_efficiency import CANDIDATES, COUNT, START
from .nextlat_v49 import HOLDOUT, LR, WIDTH
from .score_efficiency import WORLDS, N
from .study_efficiency import ARMS, LOOPS, ROWS

LIMITS = dict(
    fork=WORLDS,
    sees=WORLDS,
    observes=WORLDS,
    multiword=12,
    base=N,
    no_evidence=N,
    missing_owner=N,
    missing_item=N,
    new_owner_lookup=N,
    revision=N,
    retention=N,
)


def read(path):
    return json.loads(path.read_text())


def check_probes(data, fingerprint):
    hits = data["correct"]
    if (
        data["fingerprint"] != fingerprint
        or hits.keys() != LIMITS.keys()
        or any(type(hits[k]) is not int or not 0 <= hits[k] <= n for k, n in LIMITS.items())
    ):
        raise ValueError("Unexpected development results or snapshot")
    return hits


def confirmation(folder, report):
    fingerprints = {(r["seed"], r["arm"]): r["fingerprint"] for r in report["runs"]}
    rows = []
    for seed in SEEDS:
        row = read(folder / f"confirm_{seed}.json")
        if (row["seed"], row["start"], row["count"]) != (seed, START, COUNT) or set(row["runs"]) != set(CANDIDATES):
            raise ValueError("Unmatched confirmation worlds")
        for arm, scores in row["runs"].items():
            if scores["fingerprint"] != fingerprints[seed, arm] or set(scores["passed"]) != {
                "fork",
                "sees",
                "observes",
            }:
                raise ValueError("Confirmation snapshot mismatch")
            for ids in scores["passed"].values():
                if ids != sorted(set(ids)) or any(type(i) is not int or not 0 <= i < COUNT for i in ids):
                    raise ValueError("Invalid confirmation indices")
        rows.append(row)
    return rows


def combine(folders):
    archive = read(Path("reports/bi_liquid_v4111.json"))["runs"]
    expected = read(Path("reports/bi_liquid_v49_nextlat.json"))["language"]
    parents = {s: archive[f"{s}_coverage"]["fingerprint"] for s in SEEDS}
    controls, runs = {}, {}
    for folder in folders:
        summary = read(folder / "summary.json")
        if (summary["stream"], summary["holdout"], summary["loops"], summary["width"], summary["base_lr"]) != (
            expected["stream"],
            expected["holdout"],
            LOOPS,
            WIDTH,
            LR,
        ):
            raise ValueError("Unmatched training stream or protocol")
        for seed in SEEDS:
            ref = folder / str(seed) / "v49.probes.json"
            if ref.exists():
                scores = check_probes(read(ref), parents[seed])
                if controls.setdefault(seed, scores) != scores:
                    raise ValueError("Reference drift")
        for row in summary["runs"]:
            seed, name = row["seed"], row["arm"]
            key = seed, name
            config = ARMS[name]
            here = folder / str(seed)
            train, test = row["training"], row["evaluation"]
            if (
                key in runs
                or row != read(here / f"{name}.json")
                or row["initial"] != parents[seed]
                or row["fingerprint"] == parents[seed]
                or row["entries"] != ENTRIES
                or row["config"] != config.config()
                or train["targets"] != ROWS * WIDTH
                or train["steps"] * config.batch != ROWS
                or test["tokens"] != HOLDOUT * WIDTH
                or not all(math.isfinite(x) and x > 0 for x in (test["nll"], train["seconds"], train["peak_bytes"]))
            ):
                raise ValueError("Unmatched continuation")
            hits = check_probes(read(here / f"{name}.probes.json"), row["fingerprint"])
            runs[key] = dict(
                seed=seed,
                arm=name,
                fingerprint=row["fingerprint"],
                nll=test["nll"],
                seconds=train["seconds"],
                peak_bytes=train["peak_bytes"],
                correct=hits,
            )
    if set(controls) != set(SEEDS) or set(runs) != {(s, a) for s in SEEDS for a in ARMS}:
        raise ValueError("Incomplete comparison")
    return dict(
        stream=expected["stream"],
        holdout=expected["holdout"],
        entries=ENTRIES,
        targets=ROWS * WIDTH,
        test_targets=HOLDOUT * WIDTH,
        base_lr=LR,
        passes=LOOPS,
        configs={k: v.config() for k, v in ARMS.items()},
        limits_per_seed=LIMITS,
        parents=parents,
        frozen=controls,
        runs=[runs[s, a] for a in ARMS for s in SEEDS],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--verification", type=Path)
    args = parser.parse_args()
    report = combine(args.folders)
    if args.verification:
        report["confirmation"] = confirmation(args.verification, report)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
        f.write("\n")
