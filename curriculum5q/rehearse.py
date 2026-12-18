"""Exercise real tentative updates on a promoted controller path, with no model or training calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.development_stream import collate
from dev_slm.train.development import digest, initial, phase, restore
from dev_slm.train.scenarios import BREAKS, advance_plan
from tools.check5l import inspect_batch

from .allocation import Cursor, check
from .delivery import Curriculum, attach, replacement


def compare(batches):
    stats = Counter()
    for b in batches:
        s = b.stats
        for k in ("enabled", "physical", "padding", "workshop_segments", "dependent", "supported"):
            stats[k] += s.get(k, 0)
        stats.update(s["by_source"])
        stats.update({f"head{i}": n for i, n in enumerate(s["scored"], 1)})
    return stats


def sample(corpus, state, cursor, expected, after, extra):
    data, pin = corpus.snapshot(state, cursor)
    recovered = corpus.resume(state, json.loads(json.dumps(data)), pin)
    check(cursor == recovered, "Changed allocator state")
    first = corpus.prepare(state, cursor, 8)
    second = corpus.prepare(state, recovered, 4)
    check(data["controller"] == digest(state), "Committed early")
    for new, nxt, actual, batches, ledger in (first, second):
        check(nxt == after and actual == expected and new["update"] == after.update, "Wrong continuation")
        check(ledger["workshop"] == extra and sum(ledger["delivered"].values()) == 32, "Ledger drift")
        check(
            sum(b.stats.get("workshop_segments", 0) for b in batches) == sum(map(len, extra.values())), "Lost segment"
        )
    check(first[:3] == second[:3] and first[4] == second[4], "Resume drift")
    check(compare(first[3]) == compare(second[3]), "Charges changed")
    for name in ("input_ids", "ntp_labels", "mtp_labels"):
        wide, narrow = (np.concatenate([getattr(b.batch, name) for b in run[3]]) for run in (first, second))
        check(np.array_equal(wide, narrow), "Changed batch")


def rehearse(corpus):
    torch.set_num_threads(1)
    cursor = Cursor()
    state = initial()
    assignments = {}
    samples = []
    seen = set()
    books = Counter()
    heads = Counter()
    for u in range(1, 3053):
        before = restore(state) if u in BREAKS or len(seen) < 15 else None
        plan = advance_plan(state, "pass")
        nxt, extra = corpus.allocation.route(plan, cursor)
        assignments.update(extra)
        test = u in BREAKS
        for w in plan["windows"]:
            if w["source"] != "replay":
                continue
            n = w["id"]
            key = (phase(u), "replay" if n not in extra else "book" if w["memory"] else "local")
            if key not in seen:
                seen.add(key)
                test = True
            if n in extra:
                row, tails, e = replacement(corpus.allocation, w, extra, corpus.tok)
                batch = collate([row], corpus.tok)
                books.update(inspect_batch(batch, [row], [e], corpus.tok))
                combined = attach(batch, 0, row, tails, corpus.tok)
                heads.update({f"head{i}": v for i, v in enumerate(combined.stats["scored"], 1)})
        if test:
            sample(corpus, before, cursor, plan, nxt, extra)
            samples.append(u)
            print("checked", u, flush=True)
        cursor = nxt
    check(len(seen) == 15 and books["rows"] == 976 and books["locations"] == books["visible_decoys"] == 510, "Coverage")
    restore(state)
    return dict(
        allocation=corpus.allocation.fingerprint,
        selection=digest(assignments),
        controller=digest(state),
        sampled_updates=samples,
        widths=[4, 8],
        case="pass",
        books=books,
        workshop=heads,
        monitor=corpus.monitor,
        optimizer_steps=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("index", "workshop", "tokenizer", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    result = rehearse(Curriculum(args.index, args.workshop, args.tokenizer))
    with args.out.open("x") as out:
        json.dump(result, out, sort_keys=True)
    print(result)
