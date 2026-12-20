"""Counterfactual tests on wheel combinations forbidden to the observation generator."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from dev_slm.memory.library import Scope

from .bundle_v49 import SEEDS
from .pass_train import save
from .reasoning_depth import decode, intervention
from .study_efficiency import parent
from .supplied import Example, load
from .wheels import RINGS

PANELS = ("clean", "delay", "majority")
SPLITS = ("screen", "confirm")
N = 48


@dataclass(frozen=True)
class Trial:
    prompt: str
    records: tuple[str, ...]
    answer: str


def panel(kind, split):
    partitions = (*SPLITS, "audit")
    if kind not in PANELS or split not in partitions:
        raise ValueError("Unknown development split")
    # Same start distribution and prompt suffix in the two directions.
    rng = Random(1717 + PANELS.index(kind))
    rows = []
    seen = set()
    for _ in range(len(partitions) * N // 12):
        for wheel, source in enumerate(RINGS):
            target = RINGS[(wheel + 2) % 4]
            for q, word in enumerate(target):
                while True:
                    starts = list(range(3)) * (3 if kind == "majority" else 2)
                    if kind == "delay":
                        starts = rng.sample(range(3), 3) + rng.sample(range(3), 3)
                    else:
                        rng.shuffle(starts)
                    signs = [1] * len(starts)
                    if kind == "delay":
                        signs[3:] = [0] * 3
                    if kind == "majority":
                        # Each input has two agreeing observations and one exception.
                        for j in range(3):
                            signs[rng.choice([k for k, s in enumerate(starts) if s == j])] = -1
                    key = (wheel, q, tuple(starts), tuple(signs))
                    if key not in seen:
                        seen.add(key)
                        break
                for d in (-1, 1):
                    lines = []
                    for start, sign in zip(starts, signs, strict=True):
                        cue = "then" if sign else "hold"
                        lines.append(f" {source[start]} {cue} {source[(start + d * sign) % 3]}\n")
                    # The same full observations are visible to both interfaces.
                    pages = lines if len(lines) == 6 else [*lines[:3], *(lines[k] + lines[k + 1] for k in (3, 5, 7))]
                    rows.append(Trial("".join(lines) + f" {word} then", tuple(pages), target[(q + d) % 3]))
    start = partitions.index(split) * 2 * N
    return rows[start : start + 2 * N]


def measure(rows, words, ends, tok):
    if len(rows) != 2 * N or len(words) != len(rows) or len(ends) != len(rows):
        raise ValueError("Incomplete panel")
    hits = [tok.encode(" " + r.answer) == [w] for r, w in zip(rows, words, strict=True)]
    exact = [a and b for a, b in zip(hits, ends, strict=True)]

    def pairs(flags):
        return [i for i in range(N) if flags[2 * i] and flags[2 * i + 1]]

    return dict(first=sum(hits), pairs=pairs(hits), strict=pairs(exact), terminated=sum(ends))


@torch.inference_mode()
def reader(model, tok, rows, mode):
    # Give the reader the entire text AND six pages. No answer is passed to the model.
    examples = [Example(Scope("wheels/development", "development"), r.records, r.prompt, "") for r in rows]
    view = intervention(model, mode, None)
    predictions = []
    for i in range(0, len(rows), 24):
        predictions.extend(decode(view, tok, examples[i : i + 24]))
    words, ends = zip(*predictions, strict=True)
    return measure(rows, words, ends, tok)


@torch.inference_mode()
def baseline(job):
    tokenizer, root, out, seed, audit = job
    tok = load(tokenizer)
    model, fp = parent(root, seed)
    results = {}
    for split in ("audit",) if audit else SPLITS:
        for kind in PANELS:
            rows = panel(kind, split)
            results[split + "_" + kind] = {}
            for mode in ("zero_prompt", 8):
                score = reader(model, tok, rows, mode)
                results[split + "_" + kind][str(mode)] = score
                print(seed, split, kind, mode, score["first"], len(score["pairs"]), flush=True)
    suffix = "audit" if audit else "reader"
    save(out / f"{seed}.{suffix}.json", dict(initial=fp, results=results))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(baseline, [(a.tokenizer, a.root, a.out, s, a.audit) for s in SEEDS]))
