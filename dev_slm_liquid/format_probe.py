"""Same exception demonstrations and answers across paired surface changes."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_play import FIRST, SECOND
from .context_probe import ALL_SPLITS, GROUPS, cases, summarize
from .context_report import pack
from .format_train import ALT_A, ALT_B, args
from .interaction_probe import ORDERS as OLD_ORDERS
from .interaction_probe import panel as previous
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .wheel_probe import Trial, reader

# Each code is the order of start, first and second cue followed by a vocabulary index.
BASE = "XAB0"
LEXICONS = ((FIRST, SECOND), (ALT_A, SECOND), (FIRST, ALT_B), (ALT_A, ALT_B), (("hot", "cold"), ("summer", "winter")))
FORMATS = {
    "original": (BASE, BASE),
    "reverse": ("XBA0", "XBA0"),
    "reverse_records": ("XBA0", BASE),
    "reverse_query": (BASE, "XBA0"),
    "first_words": ("XAB1", "XAB1"),
    "second_words": ("XAB2", "XAB2"),
    "combined": ("XAB3", "XAB3"),
    "combined_records": ("XAB3", BASE),
    "combined_query": (BASE, "XAB3"),
    "AXB": ("AXB0", "AXB0"),
    "ABX": ("ABX0", "ABX0"),
    "BXA": ("BXA0", "BXA0"),
    "BAX": ("BAX0", "BAX0"),
    "joint": ("BAX3", "BAX3"),
    "new_words": ("XAB4", "XAB4"),
}
CATEGORIES = {
    "reverse": ("reverse", "reverse_records", "reverse_query"),
    "vocabulary": ("combined", "combined_records", "combined_query"),
    "structure": ("BXA", "BAX"),
}


def rewrite(line, code):
    x, a, b, *rest = line.split()
    first, second = LEXICONS[int(code[3])]
    words = dict(X=x, A=first[FIRST.index(a)], B=second[SECOND.index(b)])
    prefix = [words[c] for c in code[:3]]
    return " " + " ".join(prefix + rest) + ("\n" if rest else "")


def trials(name):
    records, question = FORMATS[name]
    rng = Random(860421)
    original = cases("exception", "final")
    rows = []
    for i in range(GROUPS):
        permutation = rng.sample(range(12), 12)
        for row in original[8 * i : 8 * i + 8]:
            lines = row.prompt.splitlines()
            moves = [rewrite(lines[k], records) for k in permutation]
            pages = tuple(moves[k] + moves[k + 1] for k in range(0, 12, 2))
            rows.append(Trial("".join(moves) + rewrite(lines[-1], question), pages, row.answer))
    return rows


def validate(tok):
    old = [cases("exception", s) for s in ALL_SPLITS] + [previous("exception", s) for s in OLD_ORDERS]
    seen = {tuple(tok.encode(r.prompt)) for rows in old for r in rows}
    total = 0
    for name in FORMATS:
        rows = trials(name)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            x, y = tuple(tok.encode(a.prompt)), tuple(tok.encode(b.prompt))
            forbidden = set(tok.encode(" " + a.answer + " " + b.answer))
            if (
                x == y
                or len(x) != 63
                or x[-3:] != y[-3:]
                or Counter(x) != Counter(y)
                or len(forbidden) != 2
                or forbidden.intersection(x)
                or x in seen
                or y in seen
            ):
                raise ValueError("Unexpected duplicate, shortcut or tokenization")
            seen.update((x, y))
            total += 2
    return total


@torch.inference_mode()
def baseline(job):
    tokenizer, root, out, seed = job
    tok = load(tokenizer)
    model, fp = parent(root, seed)
    results = {}
    for name in FORMATS:
        rows = trials(name)
        results[name] = {str(m): pack(summarize(reader(model, tok, rows, m))) for m in ("zero_prompt", 8)}
        print(seed, name, [v[1] for v in results[name].values()], flush=True)
    if _fingerprint(model) != fp:
        raise ValueError("Reader changed")
    save(out / f"{seed}.reader.json", dict(parent=fp, results=results))


if __name__ == "__main__":
    a = args()
    print(validate(load(a.tokenizer)), flush=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(baseline, [(a.tokenizer, a.root, a.out, s) for s in a.seeds]))
