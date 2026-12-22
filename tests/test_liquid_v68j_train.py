"""Matched developmental replay controls and exact update boundaries."""

from pathlib import Path

import pytest
import torch

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68j_train import JOIN, LAST, LOCK, PAIRS, PRIOR, clock, codes, plan, sources, trajectory, validate


def test_locked_paths():
    spec = plan()
    assert tuple(spec["pairs"]) == PAIRS
    prior = read(PRIOR)
    unique = set()
    for pair in spec["pairs"].values():
        assert set(pair["paths"]) == set(codes(4))
        for i, seed in enumerate(sources(pair)):
            ref = prior["records"][str(seed)]["672"]
            assert pair["paths"][str(i) * 4]["full"] == ref["full"]
        for k, row in pair["paths"].items():
            unique.add(row["full"])
            for other, v in pair["paths"].items():
                assert (row["entry"] == v["entry"]) == (k[0] == other[0])
                assert (row["window"] == v["window"]) == (k[1:3] == other[1:3])
                assert (row["follow"] == v["follow"]) == (k[3] == other[3])
        with pytest.raises(ValueError, match="Incomplete"):
            validate(pair, {}, None, None)
    assert len(unique) == 32


def test_absolute_replay_cadence_and_source_indices():
    x = torch.arange(LAST)
    xs = [x, x + LAST]
    prefix = -x[:JOIN]
    for pair in plan()["pairs"].values():
        a, b = pair["start"], pair["end"]
        for k in codes(4):
            mixed = trajectory(prefix, xs, pair, k)
            assert torch.equal(mixed[:JOIN], prefix)
            idx = torch.arange(JOIN, LAST)
            factor = torch.where(idx < a, 0, torch.where(idx >= b, 3, torch.where((idx + 1) % 3 == 0, 2, 1)))
            assert (factor == 1).sum() == 128 and (factor == 2).sum() == 64
            assert torch.equal(mixed[JOIN:], idx + LAST * torch.tensor(list(map(int, k)))[factor])
        with pytest.raises(ValueError):
            trajectory(prefix, xs, pair, "110")
    assert torch.equal(xs[1], torch.arange(LAST) + LAST)


def test_no_optimizer_resets_at_new_forks():
    state = {"state": {0: dict(step=1920), 1: dict(step=1920)}}
    clock(state, 1920, 2)
    with pytest.raises(ValueError):
        clock(state, 1920, 3)
    state["state"][1]["step"] = 1152
    with pytest.raises(ValueError):
        clock(state, 1920, 2)


def test_archived_tree_and_parent_identity():
    spec = plan()
    info = read(Path("reports/bi_liquid_v68j_replay.json"))
    prior = read(PRIOR)["records"]
    assert info["plan_sha256"] == LOCK
    assert all(info["origin"][k] == v for k, v in spec["fork"].items())
    for name, pair in spec["pairs"].items():
        nodes = info["trees"][name]
        validate(pair, nodes, info["origin"], prior)
        broken = {**nodes, "0101": {**nodes["0101"], "parent": info["origin"]}}
        with pytest.raises(ValueError, match="Unmatched"):
            validate(pair, broken, info["origin"], prior)
