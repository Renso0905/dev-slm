"""Rehearse the first 31 deliveries without updating any parameter."""

import argparse
import json
from pathlib import Path

import torch

from curriculum5q.allocation import Cursor, check
from dev_slm.data.development_sources import sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.development import digest, initial
from readiness5t.boundary import strict
from readiness5t.contract import code, isolated, read
from release5u.delivery import prepare
from release5u.image import Image
from release5u.policy import configure, scope
from release5u.report import REPORT

from .metrics import segment_loss, summarize
from .model import TIER, setup


def candidate(checkpoint):
    base = scope()
    check(base == read(REPORT)["stack"], "Changed source stack")
    return dict(
        base,
        schema="unified-readout.1",
        parent=digest(base),
        tier=TIER,
        initial=sha(checkpoint),
        tensors="8895eb68e0be33eae366f975006ccca956613b08bdb2009a14bfd8ef0fdc27cf",
        readout=code(Path(__file__).parent),
    )


def exercise(assets, tok, ck, out):
    isolated()
    contract = dict(candidate(ck), mode="frozen", training_authorized=False)
    configure(contract)
    corpus = Image(assets / "image", tok, contract["image"])
    stream = assets / "stream.json"
    check(sha(stream) == read(REPORT)["evidence"]["stream"], "Unexpected deliveries")
    reference = read(stream)
    model = setup(ck, "cuda")[0].requires_grad_(False)
    check(_fingerprint(model) == contract["tensors"], "Unexpected initial weights")
    out.mkdir(parents=True, exist_ok=False)
    state, cursor, chain = initial(), Cursor(), ""
    torch.cuda.reset_peak_memory_stats()
    with (out / "journal.jsonl").open("x") as journal, torch.no_grad():
        for u in range(1, 32):
            strict(contract)
            state, cursor, plan, batches, delivery = prepare(corpus, state, cursor)
            check(delivery == reference[u - 1], "Different observations")
            rows = [segment_loss(model, b, plan["loops"])[1] for b in batches]
            health = summarize(rows, plan["loops"])
            check(health["targets"] == delivery["row"]["heads"][0], "Different target count")
            event = dict(previous=chain, update=u, health=health, delivery=digest(delivery))
            chain = digest(event)
            journal.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
            journal.flush()
            print(u, health["loss"], flush=True)
    check(
        _fingerprint(model) == contract["tensors"] and all(p.grad is None for p in model.parameters()),
        "Frozen model changed",
    )
    check(contract == dict(candidate(ck), mode="frozen", training_authorized=False), "Candidate changed")
    packet = dict(
        contract=contract,
        fingerprint=digest(contract),
        journal=chain,
        deliveries=31,
        optimizer_steps=0,
        peak_allocated=torch.cuda.max_memory_allocated(),
    )
    (out / "result.json").write_text(json.dumps(packet, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("assets", "tok", "ck", "out"):
        parser.add_argument(name, type=Path)
    exercise(**vars(parser.parse_args()))
