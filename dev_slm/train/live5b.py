"""Replay every scheduled batch through the pinned loader and real masks without creating a learner."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.corpus import PackedCorpus, sha
from dev_slm.data.development_stream import collate
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import atomic, phase


def validate_targets(p, rows, totals, step, width):
    if sum(p.stats["by_source"].values()) != p.stats["scored"][0]:
        raise ValueError("Source target mismatch")
    for key, value in p.stats["by_source"].items():
        totals[f"targets_{width}_{key}"] += value
    mem = p.memory
    if not p.stats["positives"]:
        return
    for i, key in enumerate(mem.target_pos_ep_idx.tolist()):
        if key < 0:
            continue
        r = rows[i]
        if (
            r.source != "naming"
            or len(r.book.records) != 1
            or not r.events
            or r.events[0].kind != "name"
            or r.events[0].channel != "book"
            or r.events[0].support != (p.origins[key][2],)
            or r.book.scope.world != p.origins[key][0]
            or len(p.origins) < 2
            or not ((mem.chunk_tok_ep_idx[i, 0] == key) & mem.chunk_tok_valid[i, 0]).any()
        ):
            raise ValueError("Invalid positive")
        totals[f"negatives{width}"] += len(p.origins) - 1
    totals[f"phase_{phase(step) + 1}_batches_{width}"] += 1


def part(index, worker, width):
    torch.set_num_threads(1)
    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    docs = PackedCorpus(index, tok)
    totals = Counter()
    for u in range(worker, 3052, width):
        for start in range(32 * u + 1, 32 * (u + 1) + 1, 8):
            rows = [docs.observe(docs.slots[i], tok) for i in range(start, start + 8)]
            batch = collate(rows, tok)
            validate_targets(batch, rows, totals, u + 1, 8)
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
            trace = Counter()
            for offset in (0, 4):
                sub = rows[offset : offset + 4]
                small = collate(sub, tok)
                validate_targets(small, sub, totals, u + 1, 4)
                for field in ("input_ids", "ntp_labels", "mtp_labels"):
                    if not np.array_equal(
                        getattr(small.batch, field), getattr(batch.batch, field)[offset : offset + 4]
                    ):
                        raise ValueError("Batch-dependent main inputs or labels")
                for name in ("physical", "padding", "enabled", "duplicates", "dependent", "supported", "name_actions"):
                    trace[name] += small.stats.get(name, 0)
                for j, v in enumerate(small.stats["scored"], 1):
                    trace[f"head{j}"] += v
                totals["events"] += sum(len(row.events) for row in sub)
                totals["compute_positions4"] += small.stats["compute_positions"]
                totals["checked4"] += 1
                totals["positives4"] += small.stats["positives"]
                totals["with_positive4"] += int(small.stats["positives"] > 0)
            heads = {f"head{j}": v for j, v in enumerate(s["scored"], 1)}
            if any(v != heads.get(k, s.get(k, 0)) for k, v in trace.items()):
                raise ValueError("Batch-dependent totals or segmentation")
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
        or counts["checked4"] != 24416
        or counts["compute_positions4"] - counts["physical"] != expected["extra"]["4"]["extra_tensor_positions"]
        or counts["enabled"] != 52251
        or counts["compute_positions"] - counts["physical"] != expected["extra"]["8"]["extra_tensor_positions"]
    ):
        raise ValueError("Charged/compute mismatch")
    c = json.loads(Path("configs/phase5c.json").read_bytes())
    for width in (4, 8):
        for key, values in expected["by_source"].items():
            if counts[f"targets_{width}_{key}"] != values["head1"]:
                raise ValueError("Source reduction drift")
        if (
            counts[f"with_positive{width}"] < c[f"info_batches_{width}"]
            or min(counts[f"phase_{p}_batches_{width}"] for p in range(1, 6)) <= 0
        ):
            raise ValueError("Sparse contrastive coverage")
    atomic(out / "live.json", dict(manifest=expected["release"], counts=counts))
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    check(**vars(p.parse_args()))
