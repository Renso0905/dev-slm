"""M13 mechanism controls: matched query noise, scalar branch, frozen and initialized branches."""

from dataclasses import replace

import pytest
import torch

from dev_slm.config import RECURSIVE_M3_TIERS, estimate_recursive_params
from dev_slm.model import RecursiveSLM
from dev_slm.model.cooperation import (
    NOISE_RMS,
    RAMP,
    QueryNoise,
    ReadState,
    ReadUpdate,
    ScalarReadUpdate,
    branch_ramp,
    make_read_update,
)
from dev_slm.train.continuation import configure_read_training

BASE = RECURSIVE_M3_TIERS["M3-10M-V8K"]


@pytest.mark.parametrize(("mode", "read", "total"), [("scalar", 50176, 9918468), ("noise", 0, 9868292)])
def test_control_parameter_counts(mode, read, total):
    cfg = replace(BASE, read_mode=mode)
    model = RecursiveSLM(cfg)
    counts = estimate_recursive_params(cfg)
    assert counts["read_params"] == read
    assert counts["inference_total"] == sum(p.numel() for p in model.inference_parameters()) == total
    assert isinstance(model.core.read_update, ScalarReadUpdate if mode == "scalar" else QueryNoise)


def test_noise_matches_schedule_in_training_and_is_off_in_eval():
    torch.manual_seed(0)
    noise = QueryNoise()
    query = torch.randn(4, 8, 64, 64)  # [B, H, T, Dh]: 512 query dims, like the 10M core
    state = ReadState()
    assert noise.steer(query, state) is query
    state.value = noise(query, None, state.value)
    for k in range(1, 8):
        out = noise.train().steer(query, state)
        assert (out - query).square().mean().sqrt().item() == pytest.approx(NOISE_RMS[k], rel=0.02)
        assert torch.equal(noise.eval().steer(query, state), query)
        state.value = noise(query, None, state.value)
    noise.train().scale = 0.5
    out = noise.steer(query, state)
    assert (out - query).square().mean().sqrt().item() == pytest.approx(0.5 * NOISE_RMS[-1], rel=0.02)


def test_scalar_branch_starts_silent_and_steers_after_training_step():
    torch.manual_seed(1)
    branch = ScalarReadUpdate(64)
    query, evidence = torch.randn(2, 2, 5, 32), torch.randn(2, 2, 5, 32)
    state = ReadState(branch(query, evidence, None))
    assert state.value.shape == (2, 5, 32)
    assert torch.equal(branch.steer(query, state), query)
    assert torch.equal(branch(query, evidence, state.value), state.value)  # no recurrence across passes
    branch.out.weight.data.normal_(std=0.1)
    assert not torch.equal(branch.steer(query, state), query)


@pytest.mark.parametrize("make", [lambda: ReadUpdate(64, "additive"), lambda: ScalarReadUpdate(64)])
def test_freeze_and_output_start(make):
    torch.manual_seed(2)
    branch = make()
    inputs = {id(p) for p in branch.input_parameters()}
    configure_read_training(branch, freeze="inputs")
    assert all(p.requires_grad == (id(p) not in inputs) for p in branch.parameters())
    assert torch.count_nonzero(branch.out.weight) == 0

    branch = make()
    configure_read_training(branch, freeze="all", out_std=0.0262)
    assert not any(p.requires_grad for p in branch.parameters())
    assert branch.out.weight.square().mean().sqrt().item() == pytest.approx(0.0262, rel=0.05)

    branch = make()
    configure_read_training(branch, out_std=0.005)
    assert all(p.requires_grad for p in branch.parameters())
    assert branch.out.weight.std().item() == pytest.approx(0.005, rel=0.05)


def test_invalid_options():
    with pytest.raises(ValueError):
        configure_read_training(make_read_update(64, "noise"), freeze="inputs")
    with pytest.raises(ValueError):
        configure_read_training(ReadUpdate(64, "additive"), freeze="all")
    with pytest.raises(ValueError):
        configure_read_training(ReadUpdate(64, "additive"), freeze="some")


def test_ramp_and_scale():
    assert branch_ramp(0.0) == 0.0 and branch_ramp(1.0) == 1.0 and branch_ramp(2.0) == 1.0
    assert branch_ramp(32 / 512) == pytest.approx(RAMP[1])
    values = [branch_ramp(i / 512) for i in range(513)]
    assert values == sorted(values)
    torch.manual_seed(3)
    branch = ReadUpdate(64, "additive")
    branch.out.weight.data.normal_(std=0.1)
    query = torch.randn(1, 2, 3, 32)
    state = ReadState(branch(query, torch.randn_like(query), None))
    full = branch.steer(query, state) - query
    branch.scale = 0.25
    assert torch.allclose(branch.steer(query, state) - query, 0.25 * full, atol=1e-6)


def test_screen_scoring_and_rule():
    from dev_slm.eval.m13 import paired, score, verdict

    rows = {
        "a": dict(trial="a", kind="mutual", hop=1, correct=1),
        "b": dict(trial="b", kind="combinatorial", hop=2, correct=0),
        "c": dict(trial="c", kind="combinatorial", hop=3, correct=1),
    }
    assert score(rows) == dict(mutual=1, combinatorial=1, hop2=0, hop3=1, total=2)
    flipped = {k: dict(v, correct=1 - v["correct"]) for k, v in rows.items()}
    assert paired(rows, flipped) == dict(wins=1, losses=2)
    with pytest.raises(ValueError):
        paired(rows, {"a": rows["a"]})
    assert verdict([-3, 3], 53) == "near 0 (settled)"
    assert verdict([48, 46], 53).startswith("near additive")
    assert verdict([-37, -45], 53).startswith("clear loss")
    assert verdict([-56, -23], 53).startswith("seeds disagree")
    assert verdict([20, 25], 53).startswith("in between")
    assert verdict([20], 53) == "pending"
