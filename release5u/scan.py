"""Exercise the production packer at every address, with no optimizer or learner."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from dev_slm.train.development import REVIEWS, apply_review, digest, initial, ticket
from dev_slm.train.scenarios import advance_plan
from readiness5t.contract import binding, isolated
from training5r.ledger import TRACE

from .delivery import prepare
from .image import Image


def part(index, workshop, tokenizer, start, end):
    isolated()
    torch.set_num_threads(1)
    corpus = Image(index, tokenizer, workshop) if isinstance(workshop, str) else Curriculum(index, workshop, tokenizer)
    state = initial()
    cursor = Cursor()
    for _ in range(start):
        cursor, _ = corpus.allocation.route(advance_plan(state, "none"), cursor)
    results = []
    for u in range(start + 1, end + 1):
        state, cursor, _, batches, event = prepare(corpus, state, cursor)
        del batches
        if u in REVIEWS:
            apply_review(state, dict(**ticket(state, "fixture"), results={}, retention={}), "fixture")
        results.append(event)
        if (u - start) % 100 == 1:
            print(u, flush=True)
    return results


def run(index, workshop, tokenizer, out, workers):
    isolated()
    parent = binding()
    check(1 <= workers <= 6 and not out.exists(), "Invalid scan request")
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(part, index, workshop, tokenizer, 3052 * i // workers, 3052 * (i + 1) // workers)
            for i in range(workers)
        ]
        events = [row for task in jobs for row in task.result()]
    check(digest([e["row"] for e in events]) == TRACE == parent["trace"] and binding() == parent, "Changed delivery")
    with out.open("x") as f:
        json.dump(events, f, sort_keys=True)
    print(len(events), TRACE, digest(events))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("index", "workshop", "tokenizer", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if len(str(args.workshop)) == 64:
        args.workshop = str(args.workshop)
    run(**vars(args))
