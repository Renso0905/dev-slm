"""Readiness transfers preserve all non-moment state."""

from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.v68k_train import cross, design, validate


def example(value):
    model = torch.nn.Module()
    model.core = torch.nn.Linear(2, 1)
    model.register_buffer("reader", torch.ones(1))
    state = {
        i: dict(step=torch.tensor(1728.0), exp_avg=torch.full_like(p, value), exp_avg_sq=torch.full_like(p, value**2))
        for i, p in enumerate(model.core.parameters())
    }
    return (
        model,
        dict(param_groups=[dict(params=[0, 1], lr=0.01)], state=state),
        (torch.zeros(1), torch.ones(1)),
        dict(model=value, moments=value),
    )


def test_cross():
    a, b = example(1), example(2)
    model, opt, rng, fp = cross(a, b, 1728)
    assert model is a[0] and opt is b[1] and rng is a[2] and fp == dict(model=1, moments=2)
    assert cross(b, a, 1728)[3] == dict(model=2, moments=1)
    assert cross(a, a, 1728) == a
    for change in (
        lambda x: x[0].reader.zero_(),
        lambda x: x[1]["param_groups"][0]["params"].reverse(),
        lambda x: x[1]["state"][1]["step"].zero_(),
        lambda x: x[2][0].fill_(3),
        lambda x: x[1]["state"][0].pop("exp_avg_sq"),
    ):
        bad = deepcopy(b)
        change(bad)
        with pytest.raises(ValueError):
            cross(a, bad, 1728)


def test_plan_and_completeness():
    spec, old, replay = design()
    assert spec["paths"] == 2 * sum(len(pair["paths"]) for pair in old["pairs"].values()) == 64
    assert spec["targets_per_path"] == old["generator"]["targets_per_trajectory"] == 4349952
    for tree in replay["trees"].values():
        with pytest.raises(ValueError, match="Incomplete"):
            validate(tree, tree)
