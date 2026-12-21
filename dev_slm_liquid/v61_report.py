"""Validate the complete paired v6.1 study and write a compact, portable scorecard."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .balance_report import LIVE, joint
from .bundle_v49 import ENTRIES, SEEDS
from .context_probe import GROUPS
from .context_report import METRICS
from .nextlat_v49 import HOLDOUT, WIDTH
from .pass_report import require
from .v5_report import read, valid_positive
from .v6_balanced_train import REFERENCE
from .v6_probe import NEW
from .v6_report import summarize, validate_row
from .v6_train import POSITIONS, UPDATES
from .v61 import ARMS
from .v61_eval import BALANCED, ORDERS, REFERENCES
from .v61_residuals import BLOCKS

NAMES = (*REFERENCES, *ARMS)
EXTRA = dict(balanced=0, half=0, scalar=1, input=257, output=257, both=514, skip=1, wide=206)


def check(row, seed, arm, small, big, held):
    validate_row(row)
    require(row["held"] == held, "Changed v6 panels")
    if arm in REFERENCES:
        ref = small if arm == "3M" else big
        require(row["source_fingerprint"] == row["fingerprint"] == ref["fingerprint"], "Wrong reference")
        require(row["entries"] == ref["entries"], "Reference budget drift")
        if arm != "post_half":
            for key in ("wheels", "panels", "language", "two_tokens", "evidence", "phrase"):
                require(row[key] == ref[key], "Reference mismatch")
    else:
        require(row["arm"] == "mixed" and row["seed"] == seed, "Fit identity drift")
        require(row.get("variant", "balanced") == arm, "Wrong variant")
        require(row["source"] == big["source"] == small["start"] and row["parent"] == big["parent"], "Wrong parent")
        require(row["stream"] == small["stream"] == big["stream"], "Training stream drift")
        require(row["positions"] == POSITIONS and len(row["loss_by_64"]) * 64 == UPDATES, "Training budget drift")
        require(row["entries"] == 5_994_235 + EXTRA[arm] == row["trainable"] + ENTRIES, "Size drift")
        require(row["before"] == row["after"] == LIVE, "Live bank regression")
        require(row["start"] != row["fingerprint"], "Untrained endpoint")
        valid_positive(row["seconds"], row["peak_bytes"], *row["loss_by_64"])
    if arm in ("half", "post_half"):
        require(row["gates"] == {"pre": 0.5}, "Wrong fixed gain")
    elif arm == "scalar":
        require(0 < row["gates"]["pre"] < 1, "Invalid scalar gate")
    elif arm == "skip":
        require(math.isfinite(row["gates"]["gamma"]), "Invalid Core bypass")
    elif arm in ("input", "output", "both"):
        keys = {"input": {"pre"}, "output": {"post"}, "both": {"pre", "post"}}
        require(set(row["gates"]) == keys[arm], "Wrong gate location")
        for gate in row["gates"].values():
            for source in ("story", "question"):
                stats = gate[source]
                require(0 <= stats["mean"] <= 1 and 0 <= stats["sd"] <= 0.5, "Invalid gate stats")
    else:
        require(not row["gates"], "Unexpected gate")
    reserve = row["reserve"]
    valid_positive(reserve["nll"], reserve["rotated_nll"])
    require(0 <= reserve["correct"] <= HOLDOUT * WIDTH, "Bad reserve count")
    orders = row["orders"]
    require(len(orders["solved"]) == len(orders["exact"]) == len(ORDERS), "Missing orders")
    for ids, exact in zip(orders["solved"], orders["exact"], strict=True):
        require(ids == sorted(set(ids)) and exact == sorted(set(exact)), "Duplicate groups")
        require(set(exact) <= set(ids) <= set(range(GROUPS)), "Invalid group identity")


def compare(rows, baselines):
    gained, lost = [], []
    for row, base in zip(rows, baselines, strict=True):
        x, y = joint(row, NEW), joint(base, NEW)
        gained.append(len(x - y))
        lost.append(len(y - x))
    return dict(gained=gained, lost=lost)


def aggregate(seeds, arm, *, timing=None):
    rows = [s["arms"][arm] for s in seeds]
    result = summarize(seeds, arm, timing=arm in ARMS if timing is None else timing)
    result["reserve"] = dict(
        correct=sum(r["reserve"]["correct"] for r in rows),
        nll=round(mean(r["reserve"]["nll"] for r in rows), 6),
    )
    result["orders"] = {k: [sum(map(len, r["orders"][k])) for r in rows] for k in ("solved", "exact")}
    result["transfer"] = {k: sum(r["panels"][k]["4"][2] for r in rows) for k in ("BXA", "BAX", "new_words")}
    result["paired"] = {k: compare(rows, [s["arms"][k] for s in seeds]) for k in ("3M", "6M")}
    return result


def compact(row):
    keep = ("fingerprint", "entries", "wheels", "two_tokens", "language", "reserve", "orders", "gates")
    fit = (
        "start",
        "stream",
        "source",
        "parent",
        "rms",
        "trainable",
        "before",
        "after",
        "seconds",
        "peak_bytes",
        "loss_by_64",
    )
    return {
        **{k: row[k] for k in (*keep, *fit) if k in row},
        "solved": sorted(joint(row, NEW)),
        "exact": sorted(joint(row, NEW, "exact")),
        "wordings": {k: row["panels"][k]["4"] for k in NEW},
    }


def report(folder):
    old, balanced = read(REFERENCE), read(BALANCED)
    seeds = {}
    hashes = None
    for seed in SEEDS:
        small = old["seeds"][str(seed)]["arms"]["3M.mixed"]
        big = balanced["seeds"][str(seed)]["arms"]["mixed"]
        arms = {}
        for name in NAMES:
            item = read(folder / f"{seed}.{name}.json")
            require((item["name"], item["seed"]) == (name, seed), "Mislabeled score")
            if hashes is None:
                hashes = item["hashes"]
            require(hashes == item["hashes"], "Different reserve inputs")
            check(item["row"], seed, name, small, big, old["held"])
            row = item["row"]
            if name in BLOCKS:
                rms = read(folder / f"{seed}.{name}.rms.json")
                require(rms["fingerprint"] == row["fingerprint"] and rms["reserve"] == hashes["reserve"], "RMS drift")
                row["rms"] = rms["stats"]
            arms[name] = row
        seeds[seed] = dict(arms=arms)
    return dict(
        version="6.1",
        positions=POSITIONS,
        updates=UPDATES,
        metrics=METRICS,
        story_pool=old["story_pool"],
        held={**old["held"], **hashes},
        results={arm: aggregate(list(seeds.values()), arm) for arm in NAMES},
        seeds={seed: {arm: compact(row) for arm, row in data["arms"].items()} for seed, data in seeds.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    card = report(a.folder)
    with a.dest.open("x") as f:
        json.dump(card, f, allow_nan=False, separators=(",", ":"))
    for name, summary in card["results"].items():
        print(name, summary["groups"]["new"], summary["language"]["fresh"], summary["orders"]["solved"])
