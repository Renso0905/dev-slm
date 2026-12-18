"""Frozen inference on held curriculum samples and the complete ordinary validation census."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from curriculum5q.allocation import Cursor, check
from curriculum5q.delivery import Curriculum
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import initial, phase
from dev_slm.train.scenarios import advance_plan

from .kernel import accumulate
from .stream import prepare, reference


def run(index, workshop, tok, ck, out):
    corpus = Curriculum(index, workshop, tok)
    ref = reference()
    check(
        corpus.monitor == ref["rehearsal"]["monitor"]
        and corpus.allocation.fingerprint == ref["manifest"]["allocation"],
        "Unexpected candidate",
    )
    model, optimizer, _, _ = rt.setup(ck, "cuda")
    state = initial()
    cursor = Cursor()
    seen = set()
    samples = []
    for u in range(1, 3053):
        # Preselect from layouts and memory alone. Do not select on outcomes.
        group = [corpus.base.slots[n] for n in range(32 * u - 31, 32 * u + 1)]
        for slot in group:
            if slot["source"] != "replay":
                continue
            key = "replay" if slot["id"] in corpus.allocation.retained else "book" if slot["memory"] else "local"
            label = (phase(u) + 1, key)
            if label in seen:
                continue
            seen.add(label)
            width = 4 if key == "local" else 8
            _, nxt, plan, batches, row, elapsed = prepare(corpus, state, cursor, width)
            torch.cuda.reset_peak_memory_stats()
            result = accumulate(model, batches, plan["loops"])
            check(
                result["targets"] == row["heads"][0] and all(p.grad is None for p in model.parameters()), "Not frozen"
            )
            samples.append(
                dict(
                    update=u,
                    phase=label[0],
                    kind=key,
                    prepare=elapsed,
                    stats=row["stats"],
                    losses=result,
                    peak=torch.cuda.max_memory_allocated(),
                    ledger=row["ledger"],
                )
            )
            print(label, u, result["loss"], flush=True)
        cursor, _ = corpus.allocation.route(advance_plan(state, "none"), cursor)
        if len(seen) == 15:
            break
    check(len(samples) == 15, "Incomplete layout coverage")
    start = perf_counter()
    loss, targets = rt.ordinary(model, corpus.tok, corpus)
    torch.cuda.synchronize()
    check(
        targets == corpus.monitor["targets"]
        and not optimizer.muon.state
        and not optimizer.adamw.state
        and rt._fingerprint(model) == rt.TENSORS,
        "Monitor or frozen state changed",
    )
    result = dict(
        samples=samples,
        validation=dict(loss=loss, targets=targets, seconds=perf_counter() - start, monitor=corpus.monitor),
        optimizer_steps=0,
        weights=rt.TENSORS,
    )
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(result["validation"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "workshop", "tok", "ck", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
