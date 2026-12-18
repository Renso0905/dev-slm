"""Two-width CPU materialization using the real 5J sources plus the 5Q delivery ledger."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.development_stream import collate
from dev_slm.train.development import digest
from dev_slm.train.live5b import validate_targets
from tools.check5l import inspect_batch

from .allocation import Allocation, Cursor, check
from .delivery import Curriculum, attach, replacement


def baseline(allocation):
    cursor = Cursor()
    extra = {}
    for u in range(1, 3053):
        plan = dict(update=u, windows=[allocation.slots[n] for n in range(32 * u - 31, 32 * u + 1)])
        cursor, added = allocation.route(plan, cursor)
        extra.update(added)
    check(len(extra) == 976 and len(set(cursor.used)) == len(cursor.used), "Invalid baseline allocation")
    return extra


def prepared(rows, tok, workshop):
    batch = collate(rows, tok)
    if workshop is not None:
        i, tails = workshop
        batch = attach(batch, i, rows[i], tails, tok)
    s = batch.stats
    check(not s["duplicates"] and not s["fixture"] and s.get("dependent", 0) == s.get("supported", 0), "Unsafe batch")
    check(s["valid"] + s["padding"] == s["physical"] and s["padding"] >= 0, "Wrong charge")
    check(sum(s["by_source"].values()) == s["scored"][0], "Target charge")
    return batch


def part(index, workshop, tokenizer, extra, binding, worker, workers):
    torch.set_num_threads(1)
    corpus = Curriculum(index, workshop, tokenizer)
    check(corpus.allocation.fingerprint == binding, "Changed allocation")
    tok = corpus.tok
    totals = Counter()
    source = Counter()
    books = Counter()
    for u in range(worker, 3052, workers):
        for start in range(32 * u + 1, 32 * u + 33, 8):
            items = []
            overlay = None
            for number in range(start, start + 8):
                w = corpus.base.slots[number]
                if w["source"] != "replay":
                    row = corpus.base.observe(w, tok)
                else:
                    row, tails, e = replacement(corpus.allocation, w, extra, tok)
                    if e is not None:
                        overlay = (number - start, tails)
                        books.update(inspect_batch(collate([row], tok), [row], [e], tok))
                source[row.source] += 1
                items.append(row)
            batch = prepared(items, tok, overlay)
            validate_targets(batch, items, totals, u + 1, 8)
            s = batch.stats
            for k in (
                "physical",
                "padding",
                "enabled",
                "calls",
                "attempts",
                "hits",
                "dependent",
                "supported",
                "positives",
                "name_actions",
                "compute_positions",
                "workshop_segments",
            ):
                totals[k] += s.get(k, 0)
            totals["batches8"] += 1
            totals["with_positive8"] += int(s["positives"] > 0)
            totals["prefix"] += 8 * (batch.batch.mode == "prefix_lm")
            totals["over_budget_batches"] += int(s["padding_warning"])
            trace = Counter()
            for offset in (0, 4):
                rows = items[offset : offset + 4]
                selected = None
                if overlay and offset <= overlay[0] < offset + 4:
                    selected = overlay[0] - offset, overlay[1]
                small = prepared(rows, tok, selected)
                validate_targets(small, rows, totals, u + 1, 4)
                for field in ("input_ids", "ntp_labels", "mtp_labels"):
                    check(
                        np.array_equal(getattr(small.batch, field), getattr(batch.batch, field)[offset : offset + 4]),
                        "Batch width changed the sequence",
                    )
                for field in (
                    "physical",
                    "padding",
                    "enabled",
                    "dependent",
                    "supported",
                    "name_actions",
                    "workshop_segments",
                ):
                    trace[field] += small.stats.get(field, 0)
                for j, v in enumerate(small.stats["scored"], 1):
                    trace[f"head{j}"] += v
                totals["compute_positions4"] += small.stats["compute_positions"]
                totals["batches4"] += 1
                totals["with_positive4"] += int(small.stats["positives"] > 0)
            heads = {f"head{j}": v for j, v in enumerate(s["scored"], 1)}
            check(all(v == heads.get(k, s.get(k, 0)) for k, v in trace.items()), "Batch width changed accounting")
            totals.update(heads)
        if u % (workers * 80) == worker:
            print(worker, u, flush=True)
    return dict(counts=totals, sources=source, books=books)


def run(index, workshop, tokenizer, workers):
    a = Allocation(index, workshop)
    extra = baseline(a)
    print("Allocated", len(extra), a.fingerprint, flush=True)
    total = {k: Counter() for k in ("counts", "sources", "books")}
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(part, index, workshop, tokenizer, extra, a.fingerprint, i, workers) for i in range(workers)]
        for job in jobs:
            for k, v in job.result().items():
                total[k].update(v)
    c = total["counts"]
    check(
        total["sources"] == a.cfg["delivered_windows"]
        and c["physical"] == 100007936
        and c["prefix"] == 24416
        and c["enabled"] == 52251
        and c["batches8"] == 12208
        and c["batches4"] == 24416,
        "Delivery mismatch",
    )
    thresholds = json.loads(Path("configs/phase5c.json").read_bytes())
    for width in (4, 8):
        check(
            c[f"with_positive{width}"] >= thresholds[f"info_batches_{width}"]
            and all(c[f"phase_{i}_batches_{width}"] > 0 for i in range(1, 6)),
            "Contrastive coverage changed",
        )
        check(sum(c[f"targets_{width}_{k}"] for k in total["sources"]) == c["head1"], "Source drift")
    return dict(total, allocation=a.fingerprint, selection=digest(extra), optimizer_steps=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "workshop", "tokenizer", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    result = run(args.index, args.workshop, args.tokenizer, args.workers)
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(result)
