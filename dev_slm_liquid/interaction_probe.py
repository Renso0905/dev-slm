"""Development-only orders and counterfactuals, kept separate from practice."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_probe import ALL_SPLITS, FAMILIES, GROUPS, cases, summarize
from .context_report import pack
from .interaction_train import args
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .wheel_probe import Trial, reader

ORDERS = ("random", "blocked", "reversed")


def panel(family, order):
    """Reuse the same source and target identities, with new presentation orders."""
    rng = Random(163870 + ORDERS.index(order))
    rows = cases(family, ALL_SPLITS[ORDERS.index(order)])
    result = []

    def cues(text):
        if order != "reversed":
            return text
        words = text.split()
        words[1], words[2] = words[2], words[1]
        return " " + " ".join(words) + ("\n" if text.endswith("\n") else "")

    for group in range(GROUPS):
        indices = rng.sample(range(12), 12)
        if order == "blocked":
            # Group by the visible cue words only. The shuffle breaks ties.
            records = "".join(rows[8 * group].records).splitlines()
            keys = [tuple(x.split()[1:3]) for x in records]
            chunks = rng.sample(sorted(set(keys)), 4)
            indices.sort(key=lambda i: chunks.index(keys[i]))
        for row in rows[8 * group : 8 * group + 8]:
            lines = "".join(row.records).splitlines(keepends=True)
            lines = [cues(lines[i]) for i in indices]
            pages = tuple(lines[i] + lines[i + 1] for i in range(0, 12, 2))
            prompt = "".join(lines) + cues(row.prompt.rsplit("\n", 1)[-1])
            result.append(Trial(prompt, pages, row.answer))
    return result


def edited_cell(agreement, exception):
    """Align signs by minimum Hamming distance. Exactly one cell changes in each polarity."""
    if len(agreement) != 8 or len(exception) != 8:
        raise ValueError("Expected two complete groups")
    for flip in (0, 1):
        other = [exception[i ^ flip] for i in range(8)]
        changed = [i for i in range(8) if agreement[i].answer != other[i].answer]
        if len(changed) == 2 and changed[0] % 2 == 0 and changed[1] == changed[0] + 1:
            return changed[0] // 2, flip
    raise ValueError("Expected a one-cell edit")


def validate(tok):
    seen = {tuple(tok.encode(t.prompt)) for s in ALL_SPLITS for f in FAMILIES for t in cases(f, s)}
    total = 0
    for order in ORDERS:
        rows = {f: panel(f, order) for f in FAMILIES}
        for trials in rows.values():
            for a, b in zip(trials[::2], trials[1::2], strict=True):
                x, y = tuple(tok.encode(a.prompt)), tuple(tok.encode(b.prompt))
                absent = set(tok.encode(" " + a.answer + " " + b.answer))
                if (
                    len(absent) != 2
                    or absent.intersection(x)
                    or Counter(x) != Counter(y)
                    or x == y
                    or len(x) != 63
                    or x[-3:] != y[-3:]
                    or x in seen
                    or y in seen
                ):
                    raise ValueError("Invalid opposite pair or reused prompt")
                seen.update((x, y))
                total += 2
        locations = []
        for i in range(0, 8 * GROUPS, 8):
            a, b = (rows[f][i : i + 8] for f in ("agreement", "exception"))
            cell, flip = edited_cell(a, b)
            locations.append(cell)
            for j, t in enumerate(a):
                x, y = tok.encode(t.prompt), tok.encode(b[j ^ flip].prompt)
                changed = [k for k in range(63) if x[k] != y[k]]
                query = tok.encode(a[cell * 2].prompt)[-2:]
                expected = [k for k in range(3, 60, 5) if x[k - 2 : k] == query]
                if len(expected) != 3 or changed != expected:
                    raise ValueError("Only the edited combination's three outcomes may change")
        if Counter(locations) != Counter(list(range(4)) * 3):
            raise ValueError("Unbalanced edits")
    return total


def complete(score):
    pairs = set(score["pairs"])
    return {i for i in range(GROUPS) if all(4 * i + j in pairs for j in range(4))}


def aggregate(scores):
    return {
        "panels": {k: pack(summarize(v)) for k, v in scores.items()},
        "edits": len(complete(scores["agreement"]) & complete(scores["exception"])),
    }


@torch.inference_mode()
def baseline(job):
    tokenizer, root, out, seed = job
    tok = load(tokenizer)
    model, fp = parent(root, seed)
    results = {}
    for order in ORDERS:
        results[order] = {}
        for mode in ("zero_prompt", 8):
            scores = {f: reader(model, tok, panel(f, order), mode) for f in FAMILIES}
            results[order][str(mode)] = aggregate(scores)
            print(seed, order, mode, sum(len(v["pairs"]) for v in scores.values()), flush=True)
    if _fingerprint(model) != fp:
        raise ValueError("Changed reader")
    save(out / f"{seed}.reader.json", dict(parent=fp, results=results))


if __name__ == "__main__":
    a = args()
    print(validate(load(a.tokenizer)), flush=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(baseline, [(a.tokenizer, a.root, a.out, seed) for seed in a.seeds]))
