"""Replay every scheduled batch through the pinned loader and real masks without creating a learner."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from dev_slm.data.corpus import PackedCorpus, sha
from dev_slm.data.development_stream import collate
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import atomic


def part(index, worker, width):
    torch.set_num_threads(1)
    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    docs = PackedCorpus(index, tok)
    totals = Counter()
    for u in range(worker, 3052, width):
        for start in range(32 * u + 1, 32 * (u + 1) + 1, 8):
            rows = [docs.observe(docs.slots[i], tok) for i in range(start, start + 8)]
            batch = collate(rows, tok)
            s = batch.stats
            if s["duplicates"] or s.get("dependent", 0) != s.get("supported", 0):
                raise ValueError(start)
            for name in (
                "physical",
                "enabled",
                "attempts",
                "hits",
                "calls",
                "dependent",
                "supported",
                "padding",
                "positives",
                "compute_positions",
                "nonempty_windows",
                "attempted_windows",
                "repeats",
                "name_actions",
            ):
                totals[name] += s.get(name, 0)
            for k, v in enumerate(s["scored"], 1):
                totals[f"head{k}"] += v
            totals["batches8"] += 1
            totals["with_positive8"] += int(s["positives"] > 0)
            if rows[0].layout == "prefix_lm" and any(row.source == "naming" and row.allowed for row in rows):
                # Only these batches can possibly have positives under the single-record rule.
                for sub in (rows[:4], rows[4:]):
                    small = collate(sub, tok)
                    totals["checked4"] += 1
                    totals["positives4"] += small.stats["positives"]
                    totals["with_positive4"] += int(small.stats["positives"] > 0)
        if u % (width * 100) == worker:
            print(worker, u, flush=True)
    return totals


def check(index, out, workers):
    counts = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(part, [index] * workers, range(workers), [workers] * workers):
            counts.update(result)
    expected = json.loads((out / "accounting.json").read_bytes())
    if expected["release"] != sha(index / "manifest.json"):
        raise ValueError("Wrong accounting")
    for k in ("head1", "head2", "head3", "head4", "padding"):
        if counts[k] != expected["overall"][k]:
            raise ValueError(k)
    if (
        counts["physical"] != 100007936
        or counts["enabled"] != 52251
        or counts["compute_positions"] - counts["physical"] != expected["extra"]["8"]["extra_tensor_positions"]
    ):
        raise ValueError("Charged/compute mismatch")
    atomic(out / "live.json", dict(manifest=expected["release"], counts=counts))
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    check(**vars(p.parse_args()))
