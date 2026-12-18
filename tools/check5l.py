"""Physical mask, evidence and adaptive schedule checks for Phase 5L. No optimizer or inference."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from dev_slm.data.development_sources import sha
from dev_slm.data.development_stream import collate
from dev_slm.train.development import Pilot, initial
from dev_slm.train.scenarios import advance_plan
from tools.experience5l.catalog import FILES, code, inputs, line, targets
from tools.experience5l.generator import Address, for_window, generate, seed_for


def inspect_batch(batch, rows, episodes, tok):
    totals = Counter()
    if batch.stats["duplicates"]:
        raise ValueError("Repeated episode in a batch")
    for j, (row, e) in enumerate(zip(rows, episodes, strict=True)):
        totals["rows"] += 1
        n = len(row.ids)
        for h, value in enumerate(targets(n, row.layout), 1):
            totals[f"head{h}"] += value
        if not e.records:
            continue
        # The register inserts four positions. The preceding position predicts the first token of the name.
        active = next(r for r in e.records if r.key == "place" and r.uid in e.support)
        word = active.text.split()[-1].rstrip(".")
        start = e.text.index(word, e.evidence_start)
        before = len(tok.encode(e.text[:start].rstrip()))
        end = len(tok.encode(e.text[: start + len(word)]))
        label = before + 3
        if word in e.text[:start] or end <= before or not 128 <= label < end + 3 <= 256:
            raise ValueError("Unsafe location supervision")
        if list(batch.batch.ntp_labels[j, label : end + 3]) != list(row.ids[before:end]):
            raise ValueError("Location masked or token alignment drift")
        mem = batch.memory
        if mem is None:
            raise ValueError("Empty retrieval")
        valid = mem.chunk_tok_valid[j, 1]
        indices = mem.chunk_tok_ep_idx[j, 1][valid].tolist()
        seen = set()
        for u in set(indices):
            world, _, uid, _, _ = batch.origins[u]
            if world != e.address.world or (e.mode == "revision" and uid.endswith("@1")):
                raise ValueError("Stale or foreign evidence")
            rec = next(r for r in e.records if r.uid == uid)
            expected = tok.encode(rec.text)
            if indices.count(u) != len(expected) or mem.unique_ep_ids[u, : len(expected)].tolist() != expected:
                raise ValueError("Partial evidence")
            seen.add(uid)
        if not set(e.support) <= seen:
            raise ValueError(f"Missing support for {e.address.world}")
        order = list(dict.fromkeys(batch.origins[u][2] for u in indices if batch.origins[u][2] != "desk/guide@1"))
        if len(order) != 2 or f"desk/extra@{active.version}" not in order:
            raise ValueError("Missing matched alternative")
        totals[e.mode + "_first"] += int(order[0] == active.uid)
        totals[e.mode] += 1
        totals["locations"] += 1
        totals["location_targets"] += end - before
        totals["visible_decoys"] += int(f"desk/extra@{active.version}" in seen)
    if [totals[f"head{h}"] for h in range(1, 5)] != batch.stats["scored"]:
        raise ValueError("Mask drift")
    return totals


def physical(tokenizer, root, worker, workers):
    torch.set_num_threads(1)
    tok = inputs(tokenizer)
    buckets = defaultdict(list)
    counts = Counter()

    def flush(key):
        rows, episodes = zip(*buckets[key], strict=True)
        stats = inspect_batch(collate(rows, tok), rows, episodes, tok)
        counts.update(stats)
        buckets[key].clear()

    with (root / "lineage.jsonl").open(encoding="utf8") as stream:
        for j, raw in enumerate(stream):
            if j % workers != worker:
                continue
            v = json.loads(raw)
            if v["split"] != "train":
                continue
            a = Address(v["skill"], v["level"], v["index"], v["variant"])
            e = generate(a)
            row = e.observation(tok, v["source"], v["layout"], bool(e.records))
            key = row.layout
            buckets[key].append((row, e))
            if len(buckets[key]) == 8:
                flush(key)
    for key in buckets:
        if buckets[key]:
            flush(key)
    print("Mask check", worker, counts, flush=True)
    return counts


def controller(tok):
    state = initial()
    tests = set()
    total = 0
    for _ in range(Pilot().updates):
        for w in advance_plan(state, "pass")["windows"]:
            if w["skill"] is None:
                continue
            total += 1
            key = w["skill"], w["difficulty"], w["layout"], w["memory"], w["source"]
            if key in tests:
                continue
            tests.add(key)
            row = for_window(w, tok)
            if row != for_window(w, tok):
                raise ValueError("Unstable materialization")
            addr = Address(w["skill"], w["difficulty"], w["id"] - 1, seed_for("side", w["id"]) % 2, stream="controller")
            e = generate(addr, w["memory"])
            inspect_batch(collate([row], tok), [row], [e], tok)
    if total != 61528 or len({k[:2] for k in tests}) != 39:
        raise ValueError("Incomplete adaptive coverage")
    return dict(opportunities=total, distinct_delivered_shapes=len(tests), cells=39, feedback="synthetic pass")


def verify_files(root, expected):
    if sha(root / "manifest.json") != expected:
        raise ValueError("Wrong manifest")
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (
        manifest["training_authorized"] is not False
        or manifest["phase6"] != "hold"
        or manifest["code"] != code()
        or {k: sha(root / k) for k in FILES} != manifest["files"]
    ):
        raise ValueError("Candidate mismatch")
    return manifest


def audit(tokenizer, root, expected, workers):
    manifest = verify_files(root, expected)
    tok = inputs(tokenizer)
    counts = Counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(physical, tokenizer, root, i, workers) for i in range(workers)]
        schedule = controller(tok)
        for future in futures:
            counts.update(future.result())
    recorded = manifest["summary"]["splits"]["train"]
    if counts["locations"] != recorded["books"] or any(
        counts[k] != recorded[k] for k in ("head1", "head2", "head3", "head4", "rows")
    ):
        raise ValueError("Incomplete collator audit")
    verify_files(root, expected)
    return dict(manifest=expected, physical=counts, controller=schedule, updates=0, phase6="hold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = audit(args.tokenizer, args.root, args.manifest, args.workers)
    with args.out.open("xb") as out:
        out.write(line(result))
    print(result)
