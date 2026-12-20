"""The wide research path is isolated from the frozen v4.9 reader."""

import pytest
import torch
from torch import nn

from dev_slm_liquid.efficiency import optimizer, vocabulary_loss
from dev_slm_liquid.wide import LAYOUTS, Layout, WideBACA


def tiny(rank=32):
    return Layout(width=128, ff=256, kv=1, embedding=32, vocab=128, rank=rank)


def test_exact_wide_counts():
    assert {name: cfg.parameters() for name, cfg in LAYOUTS.items()} == {
        "proposal": 40177089,
        "dense": 60012609,
        "matched": 53377089,
        "cola": 53377089,
    }
    for layout in LAYOUTS.values():
        with torch.device("meta"):
            model = WideBACA(layout)
        assert len(model.prelude) == 2 and len(model.core) == 3
        assert sum(p.numel() for p in model.parameters()) == layout.parameters()
    with pytest.raises(ValueError):
        tiny(rank=120)


def test_treatment_keeps_core_identical_and_dense():
    torch.manual_seed(21)
    baseline = WideBACA(tiny(0))
    torch.manual_seed(21)
    model = WideBACA(tiny())
    for a, b in zip(model.core.parameters(), baseline.core.parameters(), strict=True):
        assert torch.equal(a, b)
    for block in model.core:
        assert isinstance(block.w_up, nn.Linear) and isinstance(block.w_down, nn.Linear)
    for block in [*model.prelude, model.coda]:
        assert isinstance(block.w_gate, nn.Linear)
        assert isinstance(block.w_up[1], nn.SiLU) and isinstance(block.w_down[1], nn.SiLU)
    for module in (model, baseline):
        params = [id(p) for group in module.parameter_groups_for_optim() for p in group]
        assert len(params) == len(set(params)) == len(list(module.parameters()))


@torch.no_grad()
def test_no_future_or_cross_row_visibility_or_persistent_records():
    torch.manual_seed(77)
    model = WideBACA(tiny()).eval()
    x = torch.randint(16, 128, (2, 8))
    events = torch.randint(16, 128, (2, 4))
    records = torch.randint(16, 128, (2, 3, 6))
    empty = model(x)
    full = model(x, observations=events, records=records)
    altered = x.clone()
    altered[:, 4:] = 21
    suffix = model(altered, observations=events, records=records)
    torch.testing.assert_close(full[:, :4], suffix[:, :4])
    records[0] = 29
    changed = model(x, observations=events, records=records)
    torch.testing.assert_close(changed[1], full[1])
    assert not torch.allclose(changed[0], full[0])
    assert not torch.allclose(changed, model(x, records=records))
    torch.testing.assert_close(model(x), empty)
    with pytest.raises(ValueError):
        model(x, records=records[:1])
    with pytest.raises(ValueError):
        model(x, observations=events[:1])


def check_update(device):
    model = WideBACA(tiny()).to(device)
    opt = optimizer(model, 1e-4, columns=True)
    x = torch.randint(16, 128, (2, 9), device=device)
    events = torch.randint(16, 128, (2, 4), device=device)
    records = torch.randint(16, 128, (2, 3, 6), device=device)
    start = model.core[0].w_up.weight.detach().clone()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        h = model(x[:, :-1], observations=events, records=records)
        loss = vocabulary_loss(model, h, x[:, 1:], 8)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.cell.clock.weight.grad.abs().sum() > 0
    assert model.coda.w_down[0].weight.grad.abs().sum() > 0
    opt.step()
    assert not torch.equal(start, model.core[0].w_up.weight)


def test_wide_update():
    check_update("cpu")


@pytest.mark.gpu
def test_wide_update_cuda():
    check_update("cuda")
