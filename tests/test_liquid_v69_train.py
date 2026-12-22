"""Prospective pairing, retrieval causality and return to native attention."""

from collections import Counter
from copy import deepcopy

import pytest
import torch
from torch import nn

from dev_slm_liquid.context_attention import Attentive
from dev_slm_liquid.v69_train import Fade, blend, design, strength
from dev_slm_liquid.wheel_pool import Alternative, PooledCore


def test_manifest():
    s = design()
    assert s["generator"]["targets_per_trajectory"] == 2304 * 32 * 59
    for k in ("seed", "stream", "start", "batches", "prefix", "suffix"):
        assert len({r[k] for r in s["pairs"]}) == 12
    c = Counter((p["reader"], p["first"]) for p in s["pairs"])
    assert len(c) == 6 and set(c.values()) == {2}
    assert set(s["primary"]) == {2208, 2304}
    assert [strength(t) for t in (672, 673, 1536, 1728, 1919, 1920, 2304)] == [0, 0.75, 0.75, 0.375, 0.75 / 384, 0, 0]
    assert all(strength(t) == 0 for t in range(1920, 2305))


def test_visible_bigram_read_and_gradient():
    ids = torch.tensor([[1, 2, 7, 1, 2, 8, 1, 2, 9]])
    writes = (torch.arange(9.0) / 10).view(1, -1, 1).requires_grad_()
    native = torch.full_like(writes, -0.1)
    values = blend(ids, writes, native, 0.75)
    for i in range(9):
        js = [j for j in range(2, i + 1) if torch.equal(ids[:, j - 2 : j], ids[:, i - 1 : i + 1])]
        expected = native[:, i]
        if js:
            expected = 0.25 * expected + 0.75 * (writes[:, js].mean(1) * (i + 1) ** 0.5).tanh()
        torch.testing.assert_close(values[:, i], expected)
    values[:, 7].backward()
    assert writes.grad.flatten().nonzero().flatten().tolist() == [2, 5]
    assert torch.equal(values[:, :8], blend(ids[:, :8], writes[:, :8], native[:, :8], 0.75))
    assert torch.equal(blend(ids, writes, native, 0.0), native)


class Pass(nn.Module):
    def forward(self, x, rope, *, is_causal):
        assert is_causal
        return (x,)


def test_training_only_and_native_withdrawal():
    base = nn.Module()
    base.prelude = Pass()
    base.coda = Pass()
    base.final_norm = nn.Identity()
    base.embedder = nn.Module()
    base.embedder.embed = nn.Embedding(5, 256)
    base.rope = None
    plain = Alternative(base, Attentive(PooledCore()))
    model = Fade(deepcopy(plain))
    assert list(plain.state_dict()) == list(model.state_dict())
    ids = torch.tensor([[1, 2, 3, 1, 2, 4]])
    native = plain.forward_hidden(ids, num_loops=2)[0]
    y = model.forward_hidden(ids, num_loops=2)[0]
    assert not torch.equal(y[:, 4], native[:, 4])
    torch.testing.assert_close(y[:, :4], native[:, :4], rtol=0, atol=0)
    y.square().sum().backward()
    assert model.core.base.write.weight.grad.norm() > 0
    model.update = 1919
    assert torch.equal(model.forward_hidden(ids, num_loops=2)[0], native)
    with pytest.raises(ValueError):
        model.eval().forward_hidden(ids, num_loops=2)
