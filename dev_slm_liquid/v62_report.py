"""Select a Core on the historical panels, then verify the complete matched study."""

import argparse
import json
from pathlib import Path

import torch

from .balance_report import LIVE, joint
from .bundle_v49 import ENTRIES, SEEDS
from .context_probe import GROUPS
from .context_report import METRICS
from .nextlat_v49 import HOLDOUT, WIDTH, digest
from .pass_report import require
from .pass_train import save
from .v5_report import read, valid_positive
from .v6_balanced_train import REFERENCE
from .v6_probe import NEW
from .v6_report import summarize, validate_row
from .v6_train import POSITIONS, UPDATES
from .v61_report import aggregate, compact, compare
from .v62 import BASE, CANDIDATES
from .v62_eval import HISTORY, ORDERS, REFS
from .v62_train import TRANSITION, depths


def check(row, seed, name, v6, previous):
    validate_row(row)
    require(row["held"] == v6["held"], "Wrong development panel")
    probe = row["diagnostic"]
    require(probe["correct"] == sum(row["panels"][k]["4"][0] for k in NEW), "Wrong word count")
    require(sum(probe[k] for k in ("correct", "other", "opposite")) == 384, "Wrong error count")
    if name in REFS:
        reference = previous["seeds"][str(seed)][name]
        require(
            all(row[k] == reference[k] for k in ("fingerprint", "language", "wheels", "two_tokens", "entries"))
            and sorted(joint(row, NEW)) == reference["solved"],
            "Reference drift",
        )
        return
    mode = name.removesuffix("_output")
    origin = v6["seeds"][str(seed)]
    baseline = origin["arms"]["3M.mixed"]
    require(row["variant"] == name and row["seed"] == seed and row["arm"] == "mixed", "Mismatched fit")
    require(row["parent"] == origin["parent"] and row["source"] == baseline["start"], "Parent drift")
    require(row["stream"] == baseline["stream"] and row["positions"] == POSITIONS, "Mixed budget drift")
    require(row["before"] == row["after"] == LIVE, "Memory regression")
    require(row["entries"] == ENTRIES + row["trainable"] <= 6_000_000, "Size drift")
    require(row["start"] != row["fingerprint"] and len(row["loss_by_64"]) * 64 == UPDATES, "Incomplete fit")
    require(row["depth_digest"] == digest(torch.tensor(depths(seed, mode))), "Depth drift")
    require(row["transition"] == (TRANSITION if mode == "delta" else 0), "Transition drift")
    expected = {"1", "2", "3", "4"} if mode == "requery" else set() if mode == "delta" else {"1"}
    require(set(probe["mass"]) == expected, "Unexpected attention trace")
    valid_positive(row["seconds"], row["peak_bytes"], *row["loss_by_64"])


def collect(folder, names):
    v6, previous = read(REFERENCE), read(HISTORY)
    seeds = {}
    for seed in SEEDS:
        arms = {}
        for name in names:
            item = read(folder / f"{seed}.{name}.json")
            require((item["seed"], item["name"]) == (seed, name), "Mislabeled score")
            check(item["row"], seed, name, v6, previous)
            arms[name] = item["row"]
        seeds[seed] = dict(arms=arms)
    return seeds


def rank(scores):
    return max(CANDIDATES, key=lambda k: (scores[k]["groups"], scores[k]["wheels"], -scores[k]["nll"]))


def select(folder):
    seeds = collect(folder, BASE)
    scores = {}
    for name in CANDIDATES:
        r = summarize(seeds.values(), name)
        scores[name] = dict(groups=sum(r["groups"]["new"]), wheels=r["wheels"], nll=r["language"]["fresh"]["nll"])
    return dict(selected=rank(scores), scores=scores)


def report(folder):
    selection = read(folder / "selection.json")
    require(selection == select(folder), "Selection drift")
    names = (*REFS, *BASE, selection["selected"] + "_output")
    seeds = collect(folder, names)
    hashes = None
    records = {}
    for seed, bundle in seeds.items():
        records[seed] = {"prior": read(folder / f"{seed}.prior.json")}
        for name, row in bundle["arms"].items():
            item = read(folder / f"{seed}.{name}.confirm.json")
            require((item["seed"], item["name"]) == (seed, name), "Mislabeled confirmation")
            extra = item["row"]
            if hashes is None:
                hashes = extra["hashes"]
            require(extra["hashes"] == hashes and extra["fingerprint"] == row["fingerprint"], "Confirmation drift")
            reserve, orders = extra["reserve"], extra["orders"]
            valid_positive(reserve["nll"], reserve["rotated_nll"])
            require(0 <= reserve["correct"] <= HOLDOUT * WIDTH, "Bad story total")
            require(len(orders["solved"]) == len(orders["exact"]) == len(ORDERS), "Wrong order count")
            for solved, exact in zip(orders["solved"], orders["exact"], strict=True):
                require(solved == sorted(set(solved)) and exact == sorted(set(exact)), "Duplicate group")
                require(set(exact) <= set(solved) <= set(range(GROUPS)), "Invalid group")
            row.update(reserve=reserve, orders=orders)
            records[seed][name] = dict(compact(row), diagnostic=row["diagnostic"])
            if name not in REFS:
                records[seed][name].update(depth_digest=row["depth_digest"], transition=row["transition"])
    results = {}
    for name in names:
        result = aggregate(list(seeds.values()), name, timing=name not in REFS)
        result["paired"]["control"] = compare(
            [s["arms"][name] for s in seeds.values()], [s["arms"]["control"] for s in seeds.values()]
        )
        results[name] = result
    old = read(REFERENCE)
    return dict(
        version="6.2",
        metrics=METRICS,
        updates=UPDATES,
        positions=POSITIONS,
        story_pool=old["story_pool"],
        held=old["held"],
        confirmation=hashes,
        selection=selection,
        posthoc_depth=read(folder / "depth.json"),
        results=results,
        seeds=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    output = p.add_mutually_exclusive_group(required=True)
    output.add_argument("--select", action="store_true")
    output.add_argument("--dest", type=Path)
    a = p.parse_args()
    if a.select:
        choice = select(a.folder)
        save(a.folder / "selection.json", choice)
        print(choice)
    else:
        card = report(a.folder)
        with a.dest.open("x") as f:
            json.dump(card, f, allow_nan=False, separators=(",", ":"))
        for name, row in card["results"].items():
            print(name, row["groups"]["new"], row["wheels"], row["language"]["fresh"], row["orders"]["solved"])
