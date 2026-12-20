"""Development-only tables. Every source context is visible, neither target outcome is."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .context_play import FIRST, SECOND
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .wheel_probe import N, Trial, measure, reader
from .wheels import RINGS

SPLITS = ("screen", "confirm", "audit")
ALL_SPLITS = (*SPLITS, "final")
FAMILIES = ("first", "second", "agreement", "exception")
GROUPS = N // 4


def rule(kind, exception):
    return {
        "first": (0, 0, 1, 1),
        "second": (0, 1, 0, 1),
        "agreement": (0, 1, 1, 0),
        "exception": tuple(int(i == exception) for i in range(4)),
    }[kind]


def cases(kind, split):
    """Four queries on the same demonstrations in each of two opposite plays."""
    rng = Random(893211 + ALL_SPLITS.index(split))
    rows = []
    for i in range(GROUPS):
        source = RINGS[i % 4]
        target = RINGS[(i + 2) % 4]
        q = i // 4
        table = rule(kind, (i + q + ALL_SPLITS.index(split)) % 4)
        order = rng.sample(range(12), 12)
        for query in range(4):
            for sign in (-1, 1):
                lines = []
                for j in order:
                    cell, x = divmod(j, 3)
                    step = sign * (1 - 2 * table[cell])
                    lines.append(f" {source[x]} {FIRST[cell // 2]} {SECOND[cell % 2]} {source[(x + step) % 3]}\n")
                pages = tuple(lines[j] + lines[j + 1] for j in range(0, 12, 2))
                prefix = f" {target[q]} {FIRST[query // 2]} {SECOND[query % 2]}"
                answer = target[(q + sign * (1 - 2 * table[query])) % 3]
                rows.append(Trial("".join(lines) + prefix, pages, answer))
    return rows


def validate(tok):
    seen = set()
    for split in ALL_SPLITS:
        for family in FAMILIES:
            rows = cases(family, split)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                x, y = map(tok.encode, (a.prompt, b.prompt))
                forbidden = set(tok.encode(" " + a.answer + " " + b.answer))
                if (
                    len(forbidden) != 2
                    or forbidden.intersection(x)
                    or len(x) != 63
                    or x[-3:] != y[-3:]
                    or Counter(x) != Counter(y)
                    or tuple(x) in seen
                    or tuple(y) in seen
                    or x == y
                ):
                    raise ValueError("Invalid counterfactual or duplicate")
                seen.update((tuple(x), tuple(y)))
    return len(seen)


def summarize(score):
    def groups(pairs):
        return sum(all(4 * i + j in pairs for j in range(4)) for i in range(GROUPS))

    return dict(
        first=score["first"],
        pairs=len(score["pairs"]),
        complete=groups(score["pairs"]),
        strict=groups(score["strict"]),
        terminated=score["terminated"],
    )


def grade(tok, rows, words, last):
    return summarize(measure(rows, words.tolist(), (last == tok.token_to_id("\n")).tolist(), tok))


@torch.inference_mode()
def baseline(job):
    tokenizer, root, out, seed, final = job
    tok = load(tokenizer)
    model, fp = parent(root, seed)
    result = {}
    for split in ("final",) if final else SPLITS:
        for family in FAMILIES:
            rows = cases(family, split)
            result[f"{split}_{family}"] = {
                str(mode): summarize(reader(model, tok, rows, mode)) for mode in ("zero_prompt", 8)
            }
        print(seed, split, sum(m["8"]["pairs"] for m in result.values()), flush=True)
    if _fingerprint(model) != fp:
        raise ValueError("Reader changed")
    part = "final" if final else "reader"
    save(out / f"{seed}.{part}.json", dict(parent=fp, results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    print(validate(load(a.tokenizer)), flush=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(baseline, [(a.tokenizer, a.root, a.out, s, a.final) for s in SEEDS]))
