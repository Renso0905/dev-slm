"""Counterbalance record and question tense independently on development worlds (#60)."""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from . import bundle_v418
from .score_v414 import capacity, memory
from .score_v415 import columns, crossed
from .score_v416 import TESTS, strict_hits
from .score_v417 import PROBES, depth_scores, transfer
from .score_v418 import branch, cases, cycle
from .study_v412 import SEEDS
from .study_v418 import stress
from .supplied import load
from .transfer_v418 import PAIRS, prompts
from .verify_paths import direct_pairs

START = 26100
REVERSE_START = 27500
COUNT = 16
RECORDS = (("has", "had"), ("sees", "saw"))
QUERIES = {
    "own_notice": (("owns", "owned"), ("notices", "noticed")),
    "keep_watch": (("keeps", "kept"), ("watches", "watched")),
    "hold_observe": (("holds", "held"), ("observes", "observed")),
}
TENSES = ("present", "past")
SECTIONS = ("tense", "lexical", "facts", "memory", "reverse")
ARMS = ("v418", "v419", "shuffled", "unpooled")


def substitute(text, words):
    mapping = dict(zip(("has", "saw"), words, strict=True))
    return " ".join(mapping.get(w, w) for w in text.split())


def panel(depth, record, query, *, start=START):
    """Each column has the same token length. Cross both verbs with both assignments."""
    generator = {"direct": direct_pairs, "composed": crossed}[depth]
    groups = zip(*(generator(i) for i in range(start, start + COUNT)), strict=True)
    return [
        [
            replace(
                row, records=tuple(substitute(s, record) for s in row.records), prompt=substitute(row.prompt, query)
            )
            for row in col
        ]
        for col in groups
    ]


def forms(pair):
    return {"_".join(t): words for t, words in zip(product(TENSES, repeat=2), product(*pair), strict=True)}


def tense(model, tok):
    result = {}
    for family, pair in QUERIES.items():
        for depth in ("direct", "composed"):
            scores = {}
            for r, record in forms(RECORDS).items():
                for q, query in forms(pair).items():
                    scores[f"{r}/{q}"] = strict_hits(model, tok, panel(depth, record, query))
            result[f"{family}/{depth}"] = {
                "cells": {k: int(h.sum()) for k, h in scores.items()},
                "all": int(torch.stack(list(scores.values())).all(0).sum()),
            }
            print(family, depth, result[f"{family}/{depth}"]["all"], flush=True)
    return result


def reverse(model, tok):
    """Post-fit stress test on fresh indices. Reverse record/query vocabulary roles."""
    result = {}
    for family, pair in QUERIES.items():
        for depth in ("direct", "composed"):
            trials = {}
            for tense_pair, record in forms(pair).items():
                query = tuple(RECORDS[i][1 - pair[i].index(word)] for i, word in enumerate(record))
                trials[tense_pair] = strict_hits(model, tok, panel(depth, record, query, start=REVERSE_START))
            result[f"{family}/{depth}"] = {
                "cells": {k: int(h.sum()) for k, h in trials.items()},
                "all": int(torch.stack(list(trials.values())).all(0).sum()),
            }
    return result


def facts(model, tok):
    scores = depth_scores(model, tok)
    for name, fn in (("branch", branch), ("cycle", cycle)):
        scores[name] = int(strict_hits(model, tok, cases(fn)).sum())
    for name in PROBES:
        group = columns(*TESTS[name]) if name in TESTS else columns(direct_pairs, lambda r: transfer(r, name))
        scores[name] = int(strict_hits(model, tok, group).sum())
    return scores


@torch.inference_mode()
def evaluate(model, tok, section):
    if section == "memory":
        return dict(memory=memory(model, tok), capacity=capacity(model, tok), stress=stress(model, tok))
    if section == "reverse":
        return reverse(model, tok)
    if section == "facts":
        return facts(model, tok)
    if section == "lexical":
        return {" ".join(pair): int(strict_hits(model, tok, prompts(pair)).sum()) for pair in PAIRS}
    if section == "tense":
        return tense(model, tok)
    raise ValueError("Unknown section")


def run(root, out, tok, seed, arm, sections):
    if arm == "v418":
        model = bundle_v418.load_bundle(root / str(seed) / "v418.pt")
    else:
        from .bundle_v419 import load_bundle

        snapshot = "shuffled" if arm == "shuffled" else "v419"
        model = load_bundle(out / str(seed) / f"{snapshot}.pt", control=arm == "shuffled")
        if arm == "unpooled":
            # Use the same whole-word matcher and confidence thresholds, with the
            # unmodified story embeddings for individual surface forms.
            walk = model.cell.binding.walk
            walk.predicates.lookup = walk.stories.lookup
    if model.seed != seed:
        raise ValueError("Incorrect model seed")
    before = _fingerprint(model)
    out.mkdir(parents=True, exist_ok=True)
    for section in sections:
        path = out / f"{seed}_{arm}.{section}"
        if path.exists():
            raise FileExistsError(path)
        scores = evaluate(model, tok, section)
        if before != _fingerprint(model):
            raise ValueError("Evaluation changed model state")
        print(seed, arm, section, "complete", flush=True)
        with path.open("x", encoding="utf8") as file:
            json.dump(
                dict(seed=seed, arm=arm, fingerprint=before, section=section, scores=scores), file, allow_nan=False
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    p.add_argument("--sections", choices=SECTIONS, nargs="+", default=SECTIONS)
    args = p.parse_args()
    tokenizer = load(args.tokenizer)
    for s in args.seeds:
        run(args.root, args.out, tokenizer, s, args.arm, args.sections)
