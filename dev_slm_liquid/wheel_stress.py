"""Post-hoc multi-source test. A group needs all six majority reversals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_report import read
from .wheel_eval import adapted, score, without_updates
from .wheel_pool import create
from .wheel_probe import N, Trial, reader
from .wheels import LOOPS, RINGS


def mixed(dissent):
    rng = Random(32931)
    rows = []
    for i in range(N):
        which = i % 4
        target = RINGS[which]
        q = i // 4 % 3
        sources = [x for j, x in enumerate(RINGS) if j != which]
        order = rng.sample(range(9), 9)
        for d in (-1, 1):
            lines = []
            for j in order:
                k, start = divmod(j, 3)
                source = sources[k]
                step = -d if k == dissent else d
                lines.append(f" {source[start]} then {source[(start + step) % 3]}\n")
            pages = tuple([*lines[:3], *(lines[k] + lines[k + 1] for k in (3, 5, 7))])
            rows.append(Trial("".join(lines) + f" {target[q]} then", pages, target[(q + d) % 3]))
    return rows


def summarize(scores):
    return dict(
        pairs=sum(len(s["pairs"]) for s in scores),
        groups=len(set.intersection(*(set(s["pairs"]) for s in scores))),
        strict=len(set.intersection(*(set(s["strict"]) for s in scores))),
    )


@torch.inference_mode()
def run(job):
    tokenizer, root, out, seed, base = job
    tok = load(tokenizer)
    model, initial = parent(root, seed)
    panels = [mixed(i) for i in range(3)]
    results = {} if base else dict(reader=summarize([reader(model, tok, rows, "zero_prompt") for rows in panels]))
    for arm in ("independent", "shared"):
        if base:
            key = f"{seed}.base_{arm}"
            candidate = adapted(model, out / f"{key}.pt")
        else:
            key = f"{seed}.long_{arm}"
            candidate, _ = create(model, seed)
            candidate.core.load_state_dict(torch.load(out / f"{key}.pt", map_location="cpu", weights_only=True))
        if _fingerprint(candidate) != read(out / f"{key}.json")["fingerprint"]:
            raise ValueError("Unexpected test weights")
        results[arm] = summarize([score(candidate, tok, rows, LOOPS) for rows in panels])
        if arm == "shared":
            if base:
                results["zero"] = summarize([score(without_updates(candidate), tok, rows, LOOPS) for rows in panels])
            else:
                results["no_pool"] = summarize([score(candidate, tok, rows, LOOPS, True) for rows in panels])
        del candidate
    if _fingerprint(model) != initial:
        raise ValueError("Changed reference")
    part = "base_stress" if base else "stress"
    save(out / f"{seed}.{part}.json", dict(initial=initial, results=results))
    print(seed, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--base", action="store_true")
    a = p.parse_args()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, [(a.tokenizer, a.root, a.out, s, a.base) for s in a.seeds]))
