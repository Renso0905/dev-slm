"""Offline cross-check of pinned provenance records and release payload. No original suite access."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from curriculum5q.allocation import check
from dev_slm.data.corpus import lines
from dev_slm.data.development_sources import sha
from dev_slm.tokenizer import DevelopmentalTokenizer
from readiness5t.contract import binding, isolated, read
from readiness5t.report import REPORT


def text_id(text):
    return hashlib.sha256(text.encode()).hexdigest()


def unique(rows):
    table = {(x["suite"], x["id"]): x for x in rows}
    check(len(table) == len(rows), "Repeated unit ID")
    return table


def replay(index, request, audit, tok, pins):
    units = read(index / "replay/units.json")

    def verified(path, key):
        check(sha(path) == units[key], "Provenance record drift")
        return read(path)

    trace = verified(audit / "trace.json", "trace")
    source = verified(audit / "projection.json", "projection")
    original = verified(request, "request")
    path = index.parent / "proof/unit_request.json"
    check(sha(path) == pins["unit_request"], "Inventory request drift")
    current = read(path)
    check(
        current["revision"] == original["revision"] == source["revision"] == units["revision"]
        and original["required_field"] == current["required_field"] == source["field"] == "word_prediction_corpus"
        and units["training_authorized"] is source["training_authorized"] is False,
        "Provenance scope",
    )
    facts = unique(source["records"])
    evidence = unique(trace["units"])
    expected = unique(current["units"])
    actual = unique(units["units"])
    check(set(expected) == set(actual) and len(expected) == 1049, "Unit scope")
    rebuilt = []
    seen = set()
    for i, (group, record) in enumerate(zip(original["groups"], trace["groups"], strict=True)):
        check(
            record["group"] == i and all(group[k] == record[k] for k in ("suite", "original", "split")), "Trace order"
        )
        if record["result"] != "matched":
            continue
        parts = []
        kept = []
        for number in group["original"]:
            key = (group["suite"], number)
            v = facts[key]
            log = evidence[key]
            text = v["text"]
            check(
                log["result"] == "direct"
                and log["group_result"] == "matched"
                and log["group"] == i
                and v["n"] == log["n"] == len(tok.encode(text))
                and text_id(text) == log["sha256"] == v["sha256"]
                and all(group[k] == v[k] for k in ("family", "split", "chain")),
                "Unmatched unit",
            )
            parts.append(text.strip())
            if key == ("lrffc", 402):
                other = facts["lrffc", 65]
                check(tok.encode(text) == tok.encode(other["text"]) and v["split"] == other["split"], "Alias")
                continue
            split = "validation" if v["family"] == "intraverbal-6" else v["split"]
            check(
                key not in seen
                and actual[key] == dict(v, split=split, group=i)
                and actual[key] == dict(expected[key], text=text),
                "Unit or split drift",
            )
            kept.append(number)
            seen.add(key)
        raw = " ".join(parts)
        check(text_id(raw) == group["sha256"] and len(tok.encode(raw)) == group["n"], "Original group drift")
        if kept:
            text = " ".join(actual[group["suite"], n]["text"].strip() for n in kept)
            ids = tok.encode(text)
            rebuilt.append(
                dict(group, original=kept, split=split, text=text, ids=ids, n=len(ids), sha256=text_id(text))
            )
    check(seen == set(actual) and rebuilt == read(index / "replay/forward.json"), "Rebuilt groups differ")
    groups = Counter(g["split"] for g in rebuilt)
    counts = Counter(g["split"] for g in actual.values())
    check(groups == dict(train=234, validation=9) and counts == dict(train=1002, validation=47), "Split counts")
    return dict(
        revision=units["revision"],
        trace=units["trace"],
        projection=units["projection"],
        original_request=units["request"],
        review_request=pins["unit_request"],
        groups=groups,
        units=counts,
        incomplete_groups=len(original["groups"]) - len(rebuilt),
        excluded_ids=len(evidence) - len(actual),
        retained_duplicate_ids=0,
        origin_authentication="pending",
    ), list(actual.values()) + rebuilt


def audit(index, workshop, tok, request, source):
    isolated()
    c = binding()
    check(sha(tok) == c["tokenizer"], "Wrong tokenizer")
    for folder, name in ((index, "corpus"), (workshop, "workshop")):
        m = folder / "manifest.json"
        check(sha(m) == c[name], "Manifest drift")
        for key, pin in read(m)["files"].items():
            path = (folder / key).resolve()
            check(path.is_relative_to(folder.resolve()) and sha(path) == pin, "Changed input")
    tokenizer = DevelopmentalTokenizer.load(tok)
    result, forward = replay(index, request, source, tokenizer, read(REPORT)["provenance"])
    print(result, flush=True)
    families = defaultdict(set)
    hashed = defaultdict(set)

    def register(row, kind, key):
        split = row["split"]
        check(split in ("train", "validation"), "Bad split")
        families[kind, row["family"]].add(split)
        hashed[key].add(split)

    for row in forward:
        register(row, "forward", text_id(row["text"]))
    source_ids = np.memmap(index / "index/content.bin", dtype="<u2", mode="r")
    offset = 0
    documents = 0
    it = lines(index / "index/documents.jsonl")
    from itertools import islice

    while batch := list(islice(it, 512)):
        for row, ids in zip(batch, tokenizer.encode_batch([v["text"] for v in batch]), strict=True):
            n = len(ids)
            check(
                row["offset"] == offset
                and row["n"] == n
                and source_ids[offset : offset + n].tolist() == ids
                and text_id(row["text"]) == row["clean"],
                "Source token drift",
            )
            register(row, "natural", row["clean"])
            offset += n
            documents += 1
    check(offset == len(source_ids) == 31105598 and documents == 106864, "Wrong population")
    lessons = Counter()
    for row in lines(workshop / "lineage.jsonl"):
        register(row, "workshop", row["text_sha256"])
        lessons[row["split"]] += 1
    overlap = sum(len(s) > 1 for s in families.values())
    identical = sum(len(s) > 1 for s in hashed.values())
    print("overlap", overlap, identical)
    check(not overlap and not identical, "Cross-split family or exact text overlap")
    return dict(
        replay=result,
        natural_documents=documents,
        token_ids=offset,
        workshop=lessons,
        split_family_conflicts=overlap,
        cross_split_text_hashes=identical,
        external_suite_access=False,
        rights="pending",
        semantic_overlap="pending",
        optimizer_steps=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("index", "workshop", "tok", "request", "source", "out"):
        p.add_argument(key, type=Path)
    args = vars(p.parse_args())
    out = args.pop("out")
    results = audit(**args)
    with out.open("x") as f:
        json.dump(results, f, sort_keys=True)
    print(results)
