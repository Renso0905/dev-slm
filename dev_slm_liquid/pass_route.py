"""Dispatch a mixed batch using only the public evidence and visible query."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.layers import allow_mask_to_additive

from .bundle_v49 import SEEDS
from .pass_eval import LONG, STARTS, chain, extended
from .pass_guard import bank_mode
from .pass_train import PHASES, folder, restore, save
from .supplied import inputs, load, mask, target
from .supplied_eval import generate
from .v5_reader import Reader, worlds

SAMPLE = 8


def dispatch(plan, size):
    if plan is None:
        return [4] * size
    return torch.where(plan.active[:, -1] & (plan.depth > 4), 8, 4).tolist()


@torch.inference_mode()
def predict(model, tok, examples):
    """Keep unrecognized queries at the stock four passes. Split by length and then by cue count."""
    if model.training or model.cursor.passes != 4:
        raise ValueError("Expected frozen stock reader")
    device = model.embedder.logit_gain.device
    wide = extended(model)
    by_length = defaultdict(list)
    answers = [None] * len(examples)
    depths = [None] * len(examples)
    for i, row in enumerate(examples):
        by_length[len(tok.encode(row.prompt))].append(i)
    for indices in by_length.values():
        rows = [examples[i] for i in indices]
        x, batch, events = inputs(tok, rows, device)
        prefix = events[0].prefix
        allow = mask(x.size(1), prefix, device)
        visible = model.forward_prelude_hidden(x, attention_allow_mask=allow)[:, :prefix]
        mem = model.encode_episodic_memory(batch, query_ctx=visible.mean(1))
        bias = allow_mask_to_additive(allow, dtype=torch.float32)
        plan = wide.cursor.plan(model.cell.binding.walk, mem, x, x.size(1), bias)
        groups = defaultdict(list)
        for i, d in zip(indices, dispatch(plan, len(rows)), strict=True):
            groups[d].append(i)
        for d, group in groups.items():
            reader = Reader(wide if d == 8 else model, d)
            with bank_mode(model) if d == 4 and hasattr(model, "bank_token") else nullcontext():
                result = generate(reader, tok, [examples[i] for i in group])
            if dict(reader.histogram) != {d: len(group)}:
                raise ValueError("Unexpected cache depth")
            for i, answer in zip(group, result, strict=True):
                answers[i], depths[i] = answer, d
    return answers, depths


def check(model, tok, phase, record):
    start = STARTS[phase]
    groups = worlds(start, SAMPLE)
    groups.update({key: [chain(i, d, phase) for i in range(start, start + SAMPLE)] for d, key in enumerate(LONG, 5)})
    # Interleave questions of different lengths. Only the scorer can see world IDs and answers.
    keys = [(k, i, j) for i in range(SAMPLE) for j in (0, 1) for k in groups]
    rows = [groups[k][i][j] for k, i, j in keys]
    tick = perf_counter()
    answers, depths = predict(model, tok, rows)
    elapsed = perf_counter() - tick
    good = defaultdict(list)
    for (k, i, _), r, a, d in zip(keys, rows, answers, depths, strict=True):
        if d != (8 if k in LONG else 4):
            raise ValueError("Mixed routing mismatch")
        good[k, i].append(a == target(tok, r.answer)[0])
    passed = {k: [i for i in range(SAMPLE) if all(good[k, i])] for k in groups}
    for k, hits in passed.items():
        expected = record["long"]["wide8"] if k in LONG else record["short"]["4"]
        if hits != [i for i in expected["passed"][k] if i < SAMPLE]:
            raise ValueError("Mixed score differs from isolated panels")
    if _fingerprint(model) != record["fingerprint"]:
        raise ValueError("Wrong reader")
    return dict(
        fingerprint=record["fingerprint"],
        passed=passed,
        seconds=round(elapsed, 5),
        four=depths.count(4),
        eight=depths.count(8),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--phase", choices=PHASES, required=True)
    args = p.parse_args()
    tok = load(args.tokenizer)
    for seed in SEEDS:
        here = folder(args.base, args.phase, seed)
        for arm in ("frozen", "control", "variable"):
            model = restore(args.root, here, seed, arm)
            result = check(model, tok, args.phase, json.loads((here / f"{arm}.answers.json").read_text()))
            save(here / f"{arm}.mixed.json", result)
            print(args.phase, seed, arm, result["seconds"], flush=True)
