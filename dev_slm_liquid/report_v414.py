"""Combine v4.1.4 probes only after verifying budgets, reference replays and scope."""

import argparse
import json
from pathlib import Path

from .score_v413 import N, check_holdouts
from .score_v414 import ARMS, FROZEN, validate
from .study_v412 import PROTECTED_ARMS, SEEDS
from .supplied import load


def check_memory(row):
    pairs = row["both"]
    expected = {"immediate", "retention", "varied", "latest", "revised", "neighbor", "shared", "return_a", "stay_b"}
    if row["n"] != N or set(pairs) != expected or not all(0 <= v <= N for v in pairs.values()):
        raise ValueError("Incomplete action battery")
    if not all(0 <= row[k] <= 2 * N for k in ("identical", "routed")):
        raise ValueError("Invalid history counts")
    for metric, a, b in (
        ("old_and_new", "varied", "latest"),
        ("revise_and_keep", "revised", "neighbor"),
        ("both_panels", "return_a", "stay_b"),
    ):
        if not max(0, pairs[a] + pairs[b] - N) <= row[metric] <= min(pairs[a], pairs[b]):
            raise ValueError("Inconsistent joint score")


def collect(root, archive, arm, seed):
    def read(screen):
        row = json.loads((root / f"{seed}_{arm}.{screen}").read_text())
        if row["arm"] != arm or row["screen"] != screen or (screen in ("devices", "facts") and row["device"] != "cuda"):
            raise ValueError("Invalid evaluation identity")
        validate(row["stats"], arm, seed, archive)
        return row["stats"], row["result"]

    stats, memory = read("memory")
    check_memory(memory)
    other, boundary = read("capacity")
    if (
        other != stats
        or not 0 <= boundary["full"] <= 256
        or not all(0 <= boundary[k] <= 16 for k in ("evicted", "survivor", "new", "all_sixteen"))
        or 16 * boundary["all_sixteen"] > boundary["full"]
    ):
        raise ValueError("Invalid capacity replay")
    result = dict(
        capacity=boundary,
        fingerprint=stats["fingerprint"],
        parameters=stats["parameters"],
        stream=stats["stream"],
        memory=memory,
        final_nll=stats["final_nll"],
    )
    if arm in PROTECTED_ARMS or arm in FROZEN:
        other, result["devices"] = read("devices")
        if other != stats:
            raise ValueError("Action checkpoint mismatch")
        if arm in PROTECTED_ARMS:
            other, result["facts"] = read("facts")
            if other != stats:
                raise ValueError("Fact checkpoint mismatch")
    else:
        # Matched archived results only, after live weight and stream checks.
        old = archive["runs"][f"{seed}_{arm}"]
        for k, label in (("immediate", "immediate"), ("retention", "retention"), ("return_a", "native")):
            if memory["both"][k] != old["memory_cpu"][label]:
                raise ValueError("Reference memory did not reproduce")
        result["devices"] = old["devices"]
        general = old["generalization"]
        result["facts"] = dict(
            strict=old["strict"],
            pairs=old["pairs"],
            direct={k: v["strict"] for k, v in general["direct"].items()},
            composed={k: v["strict"] for k, v in general["composition"].items()},
            proper=old["transfer_cpu"]["proper"]["strict"],
        )
    return result


def combine(root, archive):
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            row = collect(root, archive, arm, seed)
            if arm in FROZEN:
                parent = runs[f"{seed}_{FROZEN[arm]}"]
                if row["memory"]["both"]["shared"] != parent["memory"]["both"]["retention"]:
                    raise ValueError("Shared path drifted on frozen replay")
            runs[f"{seed}_{arm}"] = row
    if len({r["fingerprint"] for r in runs.values()}) != (len(ARMS) - len(FROZEN)) * len(SEEDS):
        raise ValueError("Unexpected duplicate weights")
    return dict(
        protocol="baca-v414-1",
        schedule=archive["schedule"],
        trials_per_seed=dict(archive["trials_per_seed"], memory_pairs=N, capacity_pairs=256, capacity_worlds=16),
        archived_fact_and_device_scores=["v413", "mixed413", "mixed16"],
        frozen_sources=FROZEN,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = json.loads(Path("reports/bi_liquid_v413.json").read_text())
    report = combine(args.root, archive)
    report["held_out_token_count"] = check_holdouts(load(args.tokenizer))
    with args.output.open("x", encoding="utf8") as f:
        f.write("{\n")
        for key, value in report.items():
            if key != "runs":
                f.write(f'  "{key}": {json.dumps(value)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in report["runs"].items()))
        f.write("\n  }\n}\n")
