"""Equality at expansion, read causality, training gradients and exact depth accounting."""

import pytest
import torch
from test_liquid_v49 import fixture
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.bundle_v49 import save_bundle
from dev_slm_liquid.v6 import BACA6
from dev_slm_liquid.v6_train import UPDATES
from dev_slm_liquid.v62 import ARMS, Context6, delta_read
from dev_slm_liquid.v62_train import depths


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_delta_matches_serial_state_and_gradients(device):
    x = torch.randn(3, 13, 17, device=device, dtype=torch.float64, requires_grad=True)
    q, k, v, a, b = x.split((5, 5, 5, 1, 1), dim=-1)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    alpha, beta = a.sigmoid(), 2 * b.sigmoid()
    state = x.new_zeros(3, 5, 5)
    ys = []
    for i in range(x.size(1)):
        key = k[:, i, :, None]
        state = state * alpha[:, i, :, None]
        update = beta[:, i, :, None] * (v[:, i, :, None] - state @ key)
        state = state + update @ key.mT
        ys.append((state @ q[:, i, :, None]).squeeze(-1))
    expected = torch.stack(ys, dim=1)
    result = delta_read(q, k, v, alpha.log(), beta)
    torch.testing.assert_close(result, expected)
    grad = torch.autograd.grad(result.square().sum(), x, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected.square().sum(), x)[0])


@pytest.mark.parametrize("arm", ARMS)
def test_v62_continuation(arm):
    small = BACA6.build(fixture(), "3M")
    rng = torch.random.get_rng_state()
    system = Context6.expand(small, arm)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert system.budget()["entries"] <= 6_000_000
    model = system.neural
    ids = torch.arange(24, 48).view(2, 12)
    with torch.no_grad():
        for n in (1, 4, 6):
            baseline = small.neural.forward_hidden(ids, num_loops=n)[0]
            actual = model.forward_hidden(ids, num_loops=n)[0]
            torch.testing.assert_close(actual, baseline, atol=2e-5, rtol=1e-5)
        if model.core.mode == "delta":
            model.core.mix = 1
        if model.core.mode == "requery":
            model.core.feedback.fill_(0.5)
    if model.core.mode == "split":
        assert model.core.key.weight is not model.core.match.weight
        torch.testing.assert_close(model.core.key.weight, model.core.match.weight)
    h = model.forward_hidden(ids, num_loops=4)[0]
    h[..., 0].sum().backward()
    assert all(p.grad is None for p in system.memory.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.adapted().parameters())
    ids2 = ids.clone()
    ids2[:, 6:] += 50
    with torch.no_grad():
        torch.testing.assert_close(h[:, :6], model.forward_hidden(ids2, num_loops=4)[0][:, :6])
        assert model.forward_hidden(ids, num_loops=4, disable=True)[0].isfinite().all()


@pytest.mark.parametrize("arm", ["split", "eight", "requery_output", "delta"])
def test_v62_reload(tmp_path, arm):
    s = Context6.build(fixture(), arm)
    parent = tmp_path / "parent.pt"
    path = tmp_path / "bundle.pt"
    save_bundle(s.memory, parent, arm="v49", parent=_fingerprint(s.memory))
    if arm == "delta":
        with pytest.raises(ValueError, match="transition"):
            s.export(path, parent)
        s.neural.core.mix = 1.0
    s.export(path, parent)
    restored = Context6.load(path)
    assert restored.metadata() == s.metadata()
    ids = torch.arange(24, 48).view(2, 12)
    torch.testing.assert_close(
        restored.neural.forward_hidden(ids, num_loops=4)[0], s.neural.forward_hidden(ids, num_loops=4)[0]
    )


def test_depth_budget():
    d = depths(1701, "depth")
    assert d == depths(1701, "depth") and d != depths(1702, "depth")
    assert [d.count(n) for n in [2, 4, 6]] == [512] * 3
    assert sum(d) == sum(depths(1701, "split")) == UPDATES * 4
