"""Repeat the #92 battery and add paired, unseen orders for the primary four panels."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from random import Random

import torch

from .balance_train import args
from .context_probe import ALL_SPLITS, GROUPS, cases, summarize
from .context_report import pack
from .format_probe import CATEGORIES, FORMATS, rewrite, trials
from .interaction_probe import ORDERS, panel
from .pass_report import require
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_memory import battery
from .wheel_probe import Trial, reader

PRIMARY = ("original", *CATEGORIES["vocabulary"])
PANELS = {"repeat": PRIMARY, "fresh": tuple("fresh_" + k for k in PRIMARY)}


def fresh(name, *, seed=729510, split="screen"):
    rec, query = FORMATS[name]
    rng = Random(seed)
    rows = cases("exception", split)
    result = []
    for i in range(GROUPS):
        order = rng.sample(range(12), 12)
        for row in rows[8 * i : 8 * i + 8]:
            lines = row.prompt.splitlines()
            moves = [rewrite(lines[j], rec) for j in order]
            pages = tuple(moves[j] + moves[j + 1] for j in range(0, 12, 2))
            result.append(Trial("".join(moves) + rewrite(lines[-1], query), pages, row.answer))
    return result


def panels(tok):
    result = {k: trials(k) for k in FORMATS}
    extend(tok, result, "fresh_")
    return result


def extend(tok, result, prefix, **options):
    old = [*result.values(), *(cases("exception", s) for s in ALL_SPLITS), *(panel("exception", s) for s in ORDERS)]
    seen = {tuple(tok.encode(r.prompt)) for rows in old for r in rows}
    for name in PRIMARY:
        rows = fresh(name, **options)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            x, y = tuple(tok.encode(a.prompt)), tuple(tok.encode(b.prompt))
            absent = set(tok.encode(" " + a.answer + " " + b.answer))
            require(
                len(x) == 63
                and x[-3:] == y[-3:]
                and Counter(x) == Counter(y)
                and x != y
                and len(absent) == 2
                and not absent.intersection(x)
                and x not in seen
                and y not in seen,
                "Invalid fresh pair",
            )
            seen.update((x, y))
        result[prefix + name] = rows


@torch.inference_mode()
def baseline(job):
    tokenizer, root, out, seed = job
    tok = load(tokenizer)
    model, fp = parent(root, seed)
    checks = battery(model, tok)
    require(checks["fingerprint"] == fp, "Wrong bank checkpoint")
    print(seed, "protected", checks["checks"], flush=True)
    scores = {}
    for name, rows in panels(tok).items():
        if name not in PANELS["fresh"]:
            continue
        scores[name] = {str(m): pack(summarize(reader(model, tok, rows, m))) for m in ("zero_prompt", 8)}
        print(seed, name, [v[1] for v in scores[name].values()], flush=True)
    save(out / f"{seed}.baseline.json", dict(parent=fp, bank=checks["checks"], reader=scores))


if __name__ == "__main__":
    a = args()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(baseline, [(a.tokenizer, a.root, a.out, s) for s in a.seeds]))
