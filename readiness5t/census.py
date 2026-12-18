"""Reconstruct every target count from selected segment lengths independently of the collator."""

import argparse
import json
from collections import Counter
from pathlib import Path

from curriculum5q.allocation import check
from dev_slm.data.corpus import lines
from dev_slm.data.development_sources import sha
from dev_slm.train.development import digest
from protocol5p.evidence import verify
from training5r.stream import NAMES

from .contract import binding, isolated, read, reports


def lengths(parts, prefix):
    check(
        parts and all(type(x) is int and x > 0 for x in parts) and parts[0] >= 129 and sum(parts) <= 1020,
        "Invalid independent segment",
    )
    # Four registers separate the first 96 inputs from the causal continuation.
    # Each independent tail includes its own EOS target and never crosses that boundary.
    return [parts[0] - 95 - j + (0 if prefix else 95 - j) + sum(max(0, n - j) for n in parts[1:]) for j in range(4)]


def register(index):
    folder = index.parent / "proof"
    summary = read(folder / "source_summary.json")
    source = folder / "source_register.jsonl"
    check(
        sha(source) == summary["register"] and summary["training"] is False and summary["review"] == "pending",
        "Source register drift",
    )
    archives = {}
    for catalog in sorted((index / "sources").glob("*/release.json")):
        for item in read(catalog):
            key = item["sha256"]
            file = (index / "sources" / item["path"].replace(chr(92), "/")).resolve()
            check(
                file.is_relative_to(catalog.parent.resolve())
                and file.stat().st_size == item["size"]
                and sha(file) == key
                and key not in archives,
                "Provider archive mismatch",
            )
            archives[key] = dict(provider=catalog.parent.name, source=item["url"], size=item["size"])
    check(archives == summary["archives"] and len(archives) == 16, "Missing archive")
    families = {}
    docs = {}
    raw = set()
    counts = {k: Counter() for k in summary["counts"]}
    for d, ref in zip(lines(index / "index/documents.jsonl"), lines(source), strict=True):
        check(
            all(ref[k] == d[k] for k in ref)
            and d["split"] in ("train", "validation")
            and archives[d["dataset"]]["provider"] == d["provider"]
            and families.setdefault(d["family"], d["split"]) == d["split"],
            "Bad provenance or split",
        )
        key = (d["dataset"], d["row"])
        check(key not in raw and d["id"] not in docs, "Duplicate source")
        raw.add(key)
        docs[d["id"]] = d["n"], d["split"]
        count = counts[d["provider"]]
        count[d["split"]] += 1
        count["tokens"] += d["n"]
    check(counts == summary["counts"] and len(docs) == summary["documents"] == 106864, "Source population")
    return docs, dict(
        register=summary["register"],
        provider_files=len(archives),
        counts=counts,
        documents=len(docs),
        tokens=sum(v["tokens"] for v in counts.values()),
        families=len(families),
        review=summary["review"],
    )


def base_rows(index, docs):
    material = {}
    used = set()
    for w in lines(index / "index/windows.jsonl"):
        parts = []
        for key in w["parts"]:
            n, split = docs[key]
            check(key not in used and split == "train", "Unexpected natural document")
            used.add(key)
            parts.append(n)
        check(w["id"] not in material and sum(parts) == w["n"], "Bad external pack")
        material[w["id"]] = (w["source"], parts)
    check(used == {k for k, v in docs.items() if v[1] == "train"}, "Unassigned natural document")
    for i in range(6):
        for d in lines(index / f"worlds/{i}.jsonl"):
            if d["split"] == "train":
                w = d["window"]
                check(w["id"] not in material, "Two lessons for one window")
                material[w["id"]] = (w["source"], [d["n"]])
    return material


def census(index, workshop, schedule, stream):
    docs, sources = register(index)
    material = base_rows(index, docs)
    groups = read(index / "replay/forward.json")
    supply = {d["world"]: d for d in lines(workshop / "lineage.jsonl") if d["split"] == "train"}
    families = set()
    repeats = Counter()
    chain_end = {}
    eligibility = []
    totals = Counter()
    windows = Counter()
    target_counts = Counter()
    check(len(stream) == 3052, "Missing delivery")
    for u, actual in enumerate(stream, 1):
        heads = [0] * 4
        targets = Counter(dict.fromkeys(NAMES, 0))
        counts = targets.copy()
        for n in range(32 * u - 31, 32 * u + 1):
            row = next(schedule)
            key = row["source"]
            check(n == row["id"] == row["parent_slot"] and key in NAMES, "Slot drift")
            if key == "replay":
                parts = []
                for pos in row["records"]:
                    group = groups[pos]
                    check(group["split"] == "train" and len(group["ids"]) == group["n"], "Reserved replay group")
                    if group["chain"]:
                        start = (n - 1) * 1024
                        check(start - chain_end.get(group["chain"], -1536) >= 1536, "Too little chain spacing")
                        chain_end[group["chain"]] = start + 1023
                    repeats[pos] += 1
                    parts.append(group["n"])
                check(sum(parts) == row["used"] and (windows["replay"] + 1) * 50 <= n, "Replay budget")
            elif key == "workshop":
                parts = []
                for lesson in row["lessons"]:
                    item = supply[lesson["world"]]
                    check(digest(item) == lesson["lineage"] and item["family"] not in families, "Workshop family reuse")
                    families.add(item["family"])
                    parts.append(item["token_count"])
            else:
                expected, parts = material.pop(n)
                check(key == expected, "Displaced source")
            h = lengths(parts, row["layout"] == "prefix_lm")
            targets[key] += h[0]
            counts[key] += 1
            windows[key] += 1
            heads = [a + b for a, b in zip(heads, h, strict=True)]
        check(
            actual["update"] == u
            and actual["width"] == 8
            and targets == actual["targets"]
            and counts == actual["windows"]
            and heads == actual["heads"],
            f"Label discrepancy in update {u}",
        )
        eligibility.append([u, heads, dict(counts), dict(targets)])
        totals.update(dict(enumerate(heads)))
        target_counts.update(targets)
    check(
        next(schedule, None) is None
        and not material
        and len(families) == 3324
        and set(repeats) == {i for i, g in enumerate(groups) if g["split"] == "train"},
        "Coverage",
    )
    return dict(
        providers=sources,
        windows=windows,
        targets=target_counts,
        heads=[totals[h] for h in range(4)],
        updates=len(stream),
        label_digest=digest(eligibility),
        workshop_families=len(families),
        replay_groups=len(repeats),
        replay_frequency={str(k): v for k, v in sorted(Counter(repeats.values()).items())},
    )


def run(index, workshop, prior, historical, q, r, ck, tok, out):
    isolated()
    contract = binding()
    p, allocation, _, _ = reports()
    details = verify(prior, index, workshop, historical, ck, tok)
    check(details == p["verified"], "Historical proof drift")
    check(
        sha(q / "candidate/manifest.json") == contract["schedule"]
        and sha(q / "candidate/schedule.jsonl") == allocation["manifest"]["files"]["schedule.jsonl"],
        "Missing schedule",
    )
    rows = read(r / "stream.json")["rows"]
    check(digest(rows) == contract["trace"], "Stream drift")
    result = census(index, workshop, lines(q / "candidate/schedule.jsonl"), rows)
    with out.open("x") as f:
        json.dump(dict(binding=digest(contract), sources=details, census=result), f, sort_keys=True)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "workshop", "prior", "historical", "q", "r", "ck", "tok", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
