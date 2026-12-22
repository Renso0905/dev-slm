"""CPU tests for opt-in v6.1 arms and the original paired control."""

import pytest
import torch
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.bundle_v49 import save_bundle
from dev_slm_liquid.efficiency import vocabulary_loss
from dev_slm_liquid.v6 import BACA6
from dev_slm_liquid.v6_balanced import Balanced6
from dev_slm_liquid.v6_balanced_train import check_active
from dev_slm_liquid.v61 import ARMS, Gate, Gated6
from dev_slm_liquid.v61_residuals import relative_updates

EXTRA = dict(half=0, scalar=1, input=257, output=257, both=514, skip=1, wide=206)


@pytest.mark.parametrize("variant", ARMS[1:])
def test_expansion_and_learning(variant):
    small = BACA6.build(fixture(), "3M")
    original = small.metadata()
    rng = torch.random.get_rng_state()
    system = Gated6.expand(small, variant)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert system.budget() == dict(trainable=3_537_952 + EXTRA[variant], entries=5_994_235 + EXTRA[variant])
    assert system.metadata()["variant"] == variant
    m = system.neural
    if variant != "wide":
        ref = Balanced6.expand(small).neural
        for key, value in ref.state_dict().items():
            assert torch.equal(value, m.state_dict()[key])
    ids = torch.arange(24, 48).view(2, 12)
    with torch.no_grad():
        for depth in (1, 4, 8):
            a, b = (n.forward_hidden(ids, num_loops=depth)[0] for n in (small.neural, m))
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(
                small.neural.embedder.project_logits(a), m.embedder.project_logits(b), atol=2e-5, rtol=1e-5
            )
    opt = torch.optim.AdamW(m.adapted().parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        h = m.forward_hidden(ids[:, :-1], num_loops=4)[0]
        vocabulary_loss(m, h, ids[:, 1:], 0).backward()
        opt.step()
    check_active(m)
    assert all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in m.adapted().parameters()
    )
    assert all(p.grad is None for p in system.memory.parameters())
    assert small.metadata() == original
    if variant == "half":
        before = m.forward_hidden(ids, num_loops=4)[0]
        stats = relative_updates(m, ids)
        assert stats["pre"]["applied"] == pytest.approx(stats["pre"]["raw"] / 2, abs=1e-6)
        assert stats["post"]["applied"] == stats["post"]["raw"] > 0
        assert torch.equal(before, m.forward_hidden(ids, num_loops=4)[0])
    x = ids.clone()
    x[:, 6:] += 50
    with torch.no_grad():
        a, b = (m.forward_hidden(t, num_loops=4)[0][:, :6] for t in (ids, x))
        torch.testing.assert_close(a, b)


@pytest.mark.gpu
def test_both_gates_cuda_fit():
    from dev_slm_liquid.context_fit import BATCH, WIDTH, fit

    system = Gated6.build(fixture(), "both")
    m = system.neural.cuda()
    rows = torch.arange(128 * BATCH * WIDTH, device="cuda").reshape(128, BATCH, WIDTH) % 8192
    stats = fit(m, rows, steps=128, trainable=m.adapted().parameters())
    assert len(stats["loss_by_64"]) == 2
    for gate in m.gates.values():
        assert gate.score.weight.detach().abs().sum() > 0
    check_active(m)


def test_gate_does_not_mix_tokens():
    x = torch.randn(2, 6, 256)
    for kind in ("scalar", "half", "token"):
        assert torch.as_tensor(Gate(kind)(x)).eq(0.5).all()
    g = Gate("token")
    with torch.no_grad():
        g.score.weight[0, 0] = 1
    torch.testing.assert_close(g(x), x[:, :, :1].sigmoid())


@pytest.mark.parametrize("variant", ("half", "both", "skip", "wide"))
def test_roundtrip_and_tampering(tmp_path, variant):
    s = Gated6.build(fixture(), variant)
    parent, path = tmp_path / "reader.pt", tmp_path / "v61.pt"
    save_bundle(s.memory, parent, arm="v49", parent=_fingerprint(s.memory))
    with torch.no_grad():
        for p in s.neural.adapted().parameters():
            p.add_(0.001)
    s.export(path, parent)
    parent.unlink()
    other = Gated6.load(path)
    ids = torch.arange(16, 28)[None]
    assert other.metadata() == s.metadata()
    assert torch.equal(other.generate(ids, 2), s.generate(ids, 2))
    payload = torch.load(path, weights_only=True)
    payload["adapted"]["core.base.write.weight"].zero_()
    torch.save(payload, path)
    with pytest.raises(ValueError, match="snapshot"):
        Gated6.load(path)
