"""Crossed starts and exact blocking for the prospective lineage comparison."""

from collections import Counter
from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v69_train import design as original
from dev_slm_liquid.v69b_train import ARMS, schedule
from dev_slm_liquid.v69b_train import design as previous
from dev_slm_liquid.v69c_train import design, pairs, validate


def test_fresh_balanced_blocks():
    s = design()
    b = previous()
    for k in ("generator", "panel", "intervention", "evaluation", "primary", "acquisition", "behavior"):
        assert s[k] == b[k]
    rows = s["blocks"]
    assert len(rows) == 12
    for key in ("stream", "seed", "prefix", "suffix", "batches"):
        assert len({p[key] for p in rows + b["pairs"] + original()["pairs"]}) == 36
    assert len({p["matcher"] for p in rows}) == 12
    assert len({p["start"] for block in rows for p in pairs(block)}) == 36
    order = Counter()
    for block in rows:
        assert sorted(p["reader"] for p in pairs(block)) == [1701, 1702, 1703]
        for i, p in enumerate(pairs(block)):
            order[i, p["reader"], p["first"]] += 1
    assert len(order) == 18 and set(order.values()) == {2}


def test_block_provenance():
    s = design()
    block = s["blocks"][0]
    nodes = {}
    for p in pairs(block):
        arms = {}
        for arm in ARMS:
            n = s["intervention"]["start_after"][arm]
            hashes = {str(t): arm for t in range(96, 2305, 96)}
            arms[arm] = dict(
                start_after=n,
                initial=p["start"],
                batches=p["batches"],
                matcher=block["matcher"],
                targets=4349952,
                schedule=digest(torch.tensor(schedule(n))),
                hashes=hashes,
                losses=dict.fromkeys(hashes, 1.0),
                child=dict(model=arm),
                rng=dict(cpu="same", cuda="same"),
            )
        nodes[str(p["reader"])] = arms
    validate(block, nodes, s)
    for k in ("matcher", "rng", "batches", "initial", "schedule", "targets"):
        bad = deepcopy(nodes)
        for v in bad["1702"].values():
            v[k] = "wrong"
        with pytest.raises(ValueError):
            validate(block, bad, s)
    nodes.pop("1702")
    with pytest.raises(ValueError, match="Missing lineage"):
        validate(block, nodes, s)
