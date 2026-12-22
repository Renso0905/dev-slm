"""Check actual v7 tensor identities, differentiability and information boundaries."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.model import V7, Options
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.spec import Spec
from dev_slm_liquid.v7.train import Trainer


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def book():
    return Book((Passage("a", (18, 19, 20, 18), "A", 1), Passage("b", (19, 22, 25), "B", 2)))


def test_full_ledger_shared_storage():
    with torch.device("meta"):
        m = V7()
    assert sum(p.numel() for p in m.parameters()) == Spec().count() == 99944896
    assert len(set(map(id, m.core))) == 5
    assert sum(p.numel() for p in m.core.parameters()) == 54_405_760
    assert sum(p.numel() for p in m.event.parameters()) == 157888
    assert len([p for p in m.parameters() if p.shape == (8192, 1024)]) == 1


@pytest.mark.parametrize("rounds", [2, 4, 6])
@pytest.mark.parametrize("memory", [Book(), book()])
@torch.no_grad()
def test_prefix_and_decode_cache(rounds, memory):
    m = V7.scratch(Spec.tiny()).eval()
    x = torch.arange(16, 32)
    opt = Options(rounds)
    first = m(x[:9], 8, memory, opt)
    cached = m(x, 8, memory, opt, cache=first)
    again = m(x, 8, memory, opt, cache=cached)
    full = m(x, 8, memory, opt)
    for val in (cached, again):
        torch.testing.assert_close(m.probabilities(val), m.probabilities(full), atol=2e-6, rtol=1e-4)
        assert val.trace is first.trace
    assert len(full.trace) == (min(rounds, 4) if memory.pages else 0)
    assert torch.equal(m.probabilities(full).argmax(-1), m.probabilities(again).argmax(-1))
    x[9:] = 66
    altered = m(x, 8, memory, opt)
    torch.testing.assert_close(full.hidden[:9], altered.hidden[:9], rtol=0, atol=0)
    for a, b in zip(full.slots, altered.slots, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(full.trace, altered.trace, strict=True):
        assert a["terms"] == b["terms"] and a["retained"] == b["retained"]
        assert torch.equal(a["query"], b["query"])
    torch.testing.assert_close(m.probabilities(full)[:8], m.probabilities(m(x, 8, Book(), opt))[:8])
    with pytest.raises(ValueError):
        m(x, 8, replace(memory, revision=88), opt, cache=first)
    m.tokens.weight.add_(1)
    with pytest.raises(ValueError):
        m(x, 8, memory, opt, cache=first)


def test_gradients_duplicate_pointer_and_chunking():
    m = V7.scratch(Spec.tiny())
    calls = []

    def capture(module, args, output):
        output.retain_grad()
        calls.append(output)

    m.core[0].register_forward_hook(capture)
    x = torch.arange(16, 34)
    y = x.roll(-1)
    y[3] = -100
    res = m(x, 2, book())
    assert len(calls) == 4
    assert not torch.equal(res.trace[0]["query"], res.trace[1]["query"])
    prob = m.probabilities(res)
    torch.testing.assert_close(prob.sum(-1), torch.ones(len(x)))
    assert torch.equal(prob, m.probabilities(res))
    loss = m.loss(res, y, 3)
    torch.testing.assert_close(loss, F.nll_loss(prob.log(), y))
    loss.backward()
    assert calls[0].grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    for layer in [m.dk, m.rq, m.pq, m.event.p, m.matcher.match, m.retain[0], m.copy]:
        assert layer.weight.grad.abs().sum() > 0
    assert m.loss(res, torch.full_like(y, -100)).item() == 0


def test_readout_empty_and_control():
    m = V7.scratch(Spec.tiny()).eval()
    x = torch.tensor([23])
    r = m(x, 0, book(), Options(budget=1))
    assert not r.ids.numel() and torch.isfinite(m.probabilities(r)).all()
    ref = F.linear(r.hidden, m.tokens.weight).softmax(-1)
    torch.testing.assert_close(m.probabilities(r), ref)
    fixed = m(x, 0, book(), Options(fixed_query=True))
    assert all(torch.equal(row["query"], fixed.trace[0]["query"]) for row in fixed.trace)
    with pytest.raises(ValueError):
        m(x, 1)
    with pytest.raises(ValueError):
        m(x[None], 0)


def test_restart_repeats_next_update(tmp_path):
    t = Trainer(V7.scratch(Spec.tiny()))
    path = tmp_path / "probe.pt"

    def step(t):
        x = torch.arange(12, 25)
        r = t.model(x, 4, book(), Options(2))
        loss = t.model.loss(r, x.roll(-1))
        loss.backward()
        with pytest.raises(ValueError):
            t.save(path, "v", 0)
        t.update()
        return loss

    step(t)
    t.save(path, "v", {"cut": 4})
    with pytest.raises(ValueError):
        Trainer.load(path, "wrong")
    other, cursor = Trainer.load(path, "v")
    assert other.step == 1 and cursor == {"cut": 4}
    assert torch.equal(step(t), step(other))
    for a, b in zip(t.model.parameters(), other.model.parameters(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(t.ema, other.ema, strict=True):
        assert torch.equal(a, b)


@pytest.mark.gpu
def test_full_cuda_optimizer_and_reload(tmp_path):
    from dev_slm_liquid.v7.profile import fixture, resume_check, sample

    m = V7.scratch().cuda()
    t = Trainer(m)
    data = fixture(64)
    assert sample(t, data, 256, 2, 1, 1).isfinite()
    t.update()
    assert resume_check(t, data, 256, 2, 1)["same_batch_trace_and_probabilities"]


def test_isolated_batch_normalizes_only_visible_targets():
    m = V7.scratch(Spec.tiny())
    t = Trainer(m)
    a, b = torch.arange(16, 25), torch.arange(16, 31)
    y = b.roll(-1)
    y[:4] = -100
    episodes = [(a, a.roll(-1), 4, Book()), (b, y, 7, book())]
    with torch.no_grad():
        ref = sum(m.loss(m(x, cut, lib), targets) * (targets != -100).sum() for x, targets, cut, lib in episodes) / 20
    assert t.microbatch(episodes) == pytest.approx(ref.item(), rel=1e-5)
    assert t.positions == 24
    with pytest.raises(ValueError):
        t.microbatch(episodes)
    t.update()
    with pytest.raises(ValueError):
        t.microbatch([])


def test_initial_export_is_exclusive(tmp_path):
    from dev_slm_liquid.v7.export import restore, save_initial

    path = tmp_path / "initial.pt"
    m = save_initial(path, Spec.tiny())
    with pytest.raises(FileExistsError):
        save_initial(path, Spec.tiny())
    clone = restore(path)
    args = (torch.arange(16, 28), 8, book())
    assert torch.equal(m.probabilities(m(*args)), clone.probabilities(clone(*args)))


def test_attention_matches_explicit_dense_reference():
    from dev_slm_liquid.v7.blocks import Attention, rotate

    mod = Attention(Spec.tiny())
    x = torch.randn(2, 7, 64)

    def split(z):
        return z.view(2, 7, -1, 16).transpose(1, 2)

    z = mod.pre(x)
    q = rotate(mod.qn(split(mod.q(z))))
    k = rotate(mod.kn(split(mod.k(z))))
    v = split(mod.v(z))
    logits = (q @ k.transpose(-1, -2)) / 4
    p = logits.masked_fill(torch.ones(7, 7).triu(1).bool(), -torch.inf).softmax(-1)
    y = mod.o((p @ v).transpose(1, 2).reshape(2, 7, 64))
    torch.testing.assert_close(mod(x, causal=True), y)


def test_partial_assistance_operates_on_reads():
    from dev_slm_liquid.v7.policies import Matcher

    m = Matcher(64)
    x = torch.randn(1, 7, 64)
    ids = torch.tensor([[9, 7, 8, 12, 10, 7, 8]])
    native = m(x, ids, "learned", 1, False)
    full = m(x, ids, "rows", 1, False)
    partial = m(x, ids, "rows", 0.75, False)
    torch.testing.assert_close(partial, native.lerp(full, 0.75))
    assert torch.equal(native[:, :-1], partial[:, :-1])
    assert not torch.equal(native[:, -1], full[:, -1])
