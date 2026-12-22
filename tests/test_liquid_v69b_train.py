"""Check schedule isolation and fresh paired provenance."""

from collections import Counter
from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v69_train import design as prior
from dev_slm_liquid.v69_train import strength
from dev_slm_liquid.v69b_train import ARMS, design, schedule, validate


def test_fresh_manifest():
    s = design()
    old = prior()
    for k in ("generator", "panel", "behavior", "primary", "reliability", "improvement"):
        assert old[k] == s[k]
    for k in ("seed", "stream", "start", "prefix", "suffix", "batches"):
        assert len({p[k] for p in s["pairs"] + old["pairs"]}) == 24
    order = Counter((p["reader"], p["first"]) for p in s["pairs"])
    assert len(order) == 6 and set(order.values()) == {2}


def test_exact_exposure():
    s = design()["intervention"]
    delayed, early = [schedule(s["start_after"][k]) for k in ARMS]
    assert delayed == [strength(i) for i in range(1, 2305)]
    assert delayed[:672] == [0] * 672
    assert early[:1536] == [0.75] * 1536
    assert early[672:] == delayed[672:]
    assert early[1536:1920] == [0.75 * n / 384 for n in range(383, -1, -1)]
    assert early[1920:] == [0] * 384
    assert sum(early) - sum(delayed) == 504


def test_validate_requires_matched_inputs():
    spec = design()
    p = spec["pairs"][0]
    nodes = {}
    for k in ARMS:
        offset = spec["intervention"]["start_after"][k]
        hashes = {str(i): k for i in range(96, 2305, 96)}
        nodes[k] = dict(
            initial=p["start"],
            batches=p["batches"],
            targets=4349952,
            start_after=offset,
            schedule=digest(torch.tensor(schedule(offset))),
            hashes=hashes,
            losses=dict.fromkeys(hashes, 1.0),
            child=dict(model=k),
            rng={"cpu": "same", "cuda": "same"},
        )
    validate(p, nodes, spec)
    for field in ("rng", "initial", "targets", "batches", "schedule", "start_after"):
        bad = deepcopy(nodes)
        bad["early"][field] = None
        with pytest.raises(ValueError):
            validate(p, bad, spec)
