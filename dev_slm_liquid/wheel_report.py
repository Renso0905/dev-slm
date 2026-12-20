"""Validate paired runs before summarizing the independent Core experiments."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .bundle_v49 import ENTRIES, SEEDS
from .pass_report import require
from .v5_report import MEMORY, counts, read, valid_positive
from .v5_train import LIMIT
from .wheel_probe import PANELS, SPLITS, N
from .wheels import BATCH, BEATS, LOOPS, STEPS

DESIGNS = {"original": "", "pooled": "pool_", "extended": "long_", "long_original": "base_"}
TRIALS = N * len(PANELS)


def compact(p):
    hits, strict = p["pairs"], p["strict"]
    require(hits == sorted(set(hits)) and set(hits) <= set(range(N)), "Invalid pair IDs")
    require(strict == sorted(set(strict)) and set(strict) <= set(hits), "Invalid termination IDs")
    require(
        2 * len(hits) <= p["first"] <= N + len(hits) and 2 * len(strict) <= p["terminated"] <= 2 * N,
        "Impossible counts",
    )
    result = dict(first=p["first"], pairs=len(hits), strict=len(strict), terminated=p["terminated"])
    if "wins" in p:
        valid_positive(p["nll"])
        require(0 <= p["wins"] <= N, "Invalid post-hoc preference")
        result.update(wins=p["wins"], nll=p["nll"])
    return result


def collect(out, seed):
    def get(key):
        return read(out / f"{seed}.{key}.json")

    parent = get("parent.eval")
    fp = parent["fingerprint"]
    require(parent["initial"] == fp and parent["bank"] == MEMORY, "Unverified protected parent")
    reader = {}
    for part in ("reader", "audit"):
        baseline = get(part)
        require(baseline["initial"] == fp, "Reader mismatch")
        reader.update({k: {a: compact(p[a]) for a in ("8", "zero_prompt")} for k, p in baseline["results"].items()})
    require(set(reader) == {s + "_" + k for s in (*SPLITS, "audit") for k in PANELS}, "Incomplete reader screen")
    require(all(r["zero_prompt"]["pairs"] == 0 for r in reader.values()), "Reader can solve these pairs")
    arms = {}
    changes = {}
    for prefix in DESIGNS.values():
        pooled = prefix in ("pool_", "long_")
        for arm in ("shared", "independent"):
            key = prefix + arm
            fit, ev = get(key), get(key + ".eval")
            require(
                (fit["seed"], fit["arm"], fit["initial"], fit["fingerprint"]) == (seed, arm, fp, ev["fingerprint"])
                and ev["initial"] == fp
                and ev["held"] == parent["held"],
                "Unpaired run",
            )
            require(ENTRIES < fit["entries"] <= LIMIT, "Outside budget")
            steps = STEPS * (3 if prefix in ("long_", "base_") else 1)
            require(len(fit["loss_by_64"]) == steps // 64, "Wrong training budget")
            valid_positive(fit["seconds"], fit["peak_bytes"], ev["language"], *fit["loss_by_64"])
            if prefix == "pool_":
                require(fit["stream"] == arms[arm]["fit"]["stream"], "Changed stream")
            if prefix == "long_":
                require(fit["start"] == arms["pool_" + arm]["fit"]["start"], "Changed initialization")
            if prefix == "base_":
                require(fit["stream"] == arms["long_" + arm]["fit"]["stream"], "Unmatched extended stream")
                require(fit["outside"] == arms[arm]["fit"]["outside"], "Unmatched outer layers")
            if key in ("long_shared", "base_shared"):
                patch = get("interchange" if pooled else "base_interchange")
                changes["pooled" if pooled else "original"] = patch["panels"]
                require(patch["fingerprint"] == fit["fingerprint"], "Wrong interchange run")
                for name in PANELS:
                    item = patch["panels"][name]
                    require(item["normal"] == ev["panels"]["audit_" + name]["4"]["pairs"], "Changed paired hits")
                    for layer in ("prelude", "core", "summary") if pooled else ("prelude", "core"):
                        scores = item[layer]
                        counts(scores, dict(kept=N, reversed=N))
                        require(sum(scores.values()) <= len(item["normal"]), "Overlapping reversals")
            panels = {k: {a: compact(p) for a, p in modes.items()} for k, modes in ev["panels"].items()}
            require(all(m["suffix"]["pairs"] == 0 for m in panels.values() if "suffix" in m), "Suffix leakage")
            bank = None if pooled else counts(ev["bank"], MEMORY)
            arms[key] = dict(fit=fit, panels=panels, language=ev["language"], unprotected_bank=bank)
        left, right = (arms[prefix + a]["fit"] for a in ("shared", "independent"))
        tag = "start" if pooled else "outside"
        require(
            left[tag] == right[tag] and left["stream"] != right["stream"] and left["entries"] == right["entries"],
            "Wrong comparison",
        )
    stress = {}
    for name, file, modes in (
        ("pooled", "stress", ("reader", "independent", "shared", "no_pool")),
        ("original", "base_stress", ("independent", "shared", "zero")),
    ):
        record = get(file)
        require(record["initial"] == fp, "Changed stress parent")
        stress[name] = record["results"]
        for mode in modes:
            item = stress[name][mode]
            counts(item, dict(groups=N, strict=N, pairs=3 * N))
            require(item["strict"] <= item["groups"] <= item["pairs"] // 3, "Impossible six-way count")
    return dict(
        stress=stress,
        patch=changes,
        initial=fp,
        held=parent["held"],
        bank=parent["bank"],
        language=parent["language"],
        reader=reader,
        parent={k: compact(p["4"]) for k, p in parent["panels"].items()},
        arms=arms,
    )


def decision(full, controls):
    """Apply the same paired criterion to each control as well as the strongest pooled score."""
    require(len(full) == len(SEEDS) and all(len(r) == len(full) for r in controls), "Missing seed")
    deltas = [[a - b for a, b in zip(full, base, strict=True)] for base in controls]
    gain = sum(full) - max(map(sum, controls))
    passed = 10 * gain >= TRIALS * len(full) and all(min(d) >= 0 and sum(x > 0 for x in d) >= 2 for d in deltas)
    return dict(gain_pp=round(100 * gain / (len(full) * TRIALS), 2), passes=passed)


def compare(runs, prefix, split):
    keys = [split + "_" + k for k in PANELS]
    records = [r["arms"][prefix + "shared"]["panels"] for r in runs]
    control = [r["arms"][prefix + "independent"]["panels"] for r in runs]

    def totals(name, metric="pairs", source=records):
        return [sum(row[k][name][metric] for k in keys) for row in source]

    parent = totals("parent") if split == "audit" else [sum(r["parent"][k]["pairs"] for k in keys) for r in runs]
    ablation = totals("no_pool" if prefix in ("long_", "pool_") else "zero")
    null = totals("4", source=control)
    full = totals("4")
    return dict(
        pairs=full,
        strict=totals("4", "strict"),
        first=totals("4", "first"),
        parent=parent,
        control=null,
        ablation=ablation,
        adjacent=totals("adjacent"),
        matched_gain_pp=round(100 * (sum(full) - sum(null)) / (len(runs) * TRIALS), 2),
        by_depth={d: sum(totals(d)) for d in ("1", "2", "4", "8")},
        by_panel={k: sum(p[k]["4"]["pairs"] for p in records) for k in keys},
        **decision(full, [parent, null, ablation]),
    )


def report(out):
    runs = {s: collect(out, s) for s in SEEDS}
    rows = list(runs.values())
    require(len({r["held"] for r in rows}) == 1, "Different story evaluation")
    results = {}
    for name, prefix in DESIGNS.items():
        splits = (*SPLITS, "audit") if prefix in ("long_", "base_") else SPLITS
        results[name] = {split: compare(rows, prefix, split) for split in splits}
    return dict(
        pairs_per_seed=TRIALS,
        short_tokens=BATCH * STEPS * (4 * BEATS - 1),
        long_multiplier=3,
        training_passes=LOOPS,
        mean_parent_nll=mean(r["language"] for r in rows),
        results=results,
        seeds=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    study = report(args.out)
    with args.output.open("x") as f:
        json.dump(study, f, allow_nan=False, separators=(",", ":"))
    print(json.dumps(study["results"], indent=2))
