"""Untrained structural checks. No optimization, corpus, or benchmark access."""

from dataclasses import replace

import pytest
import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v7.export import restore as restore70
from dev_slm_liquid.v7.model import V7
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v7.spec import Spec as Base
from dev_slm_liquid.v71.curriculum import acquisition_groups, apply_pairs, schedule
from dev_slm_liquid.v71.decoder import spans
from dev_slm_liquid.v71.export import restore, save_initial
from dev_slm_liquid.v71.memory import resolve
from dev_slm_liquid.v71.model import V71
from dev_slm_liquid.v71.session import generate
from dev_slm_liquid.v71.spec import Options, Spec

X = torch.tensor([20, 21, 22, 23])
OPT = Options(separator=99)
A = Passage("a", (20, 99, 40, 99, 25), "first", 0)
B = Passage("b", (25, 99, 41, 99, 28), "second", 0)
BOOK = Book((A, B))


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def model():
    return V71.scratch(Spec.tiny()).eval()


def test_count_and_export(tmp_path):
    assert Base().count() == 99_944_896
    assert Spec().count() == 100_000_000
    with torch.device("meta"):
        # v7.Event initializes a buffer from tensors. Use only shape operations here.
        m = V71()
        assert sum(p.numel() for p in m.parameters()) == Spec().count()
    path = tmp_path / "scratch.pt"
    m = save_initial(path, Spec.tiny())
    with pytest.raises(FileExistsError):
        save_initial(path, Spec.tiny())
    with pytest.raises(ValueError):
        restore70(path)
    a, b = [net.probabilities(net(X, 2, BOOK, OPT)) for net in (m, restore(path))]
    assert torch.equal(a, b)


def test_equal_times_independent_writes_and_elapsed_time(model):
    opts = replace(OPT, evidence=False)

    def state(second, reverse=False):
        pages = (second, A) if reverse else (A, second)
        r = model(X, 3, Book(pages), opts)
        assert not r.ids.numel()
        return r.banks[(), (20,)]

    same = replace(B, ids=(20, 99, 41, 99, 28))
    h, _, matrix, _ = state(same)
    assert matrix.shape == (32, 16)
    assert torch.equal(h, state(same, True)[0])
    other = replace(same, ids=(*same.ids[:-1], 32))
    assert not torch.equal(h, state(other)[0])
    assert not torch.equal(matrix, state(other)[2])
    assert not torch.equal(h, state(replace(same, event_time=10))[0])
    with pytest.raises(ValueError):
        state(replace(same, event_time=-1))
    separate = model(X, 3, BOOK, opts)
    assert len(separate.banks) == 2
    assert torch.equal(separate.banks[(), (20,)][0], model(X, 3, Book((A,)), opts).banks[(), (20,)][0])


@pytest.mark.parametrize("rounds", [2, 4, 6])
def test_unretained_events_cannot_affect_answer(model, rounds):
    opts = replace(OPT, budget=1, rounds=rounds)
    empty = model(X, 2, options=opts)
    for policy in (
        opts,
        replace(OPT, rounds=rounds, search=False),
        replace(OPT, rounds=rounds, budget=0),
        replace(OPT, rounds=rounds, episodic=False, evidence=False),
    ):
        r = model(X, 2, BOOK, policy)
        assert not r.ids.numel() and not r.banks
        assert torch.equal(r.hidden, empty.hidden)
        assert torch.equal(r.decisions, empty.decisions)
        assert all(torch.equal(a, b) for a, b in zip(r.slots, empty.slots, strict=True))
        assert torch.equal(model.probabilities(r), model.probabilities(empty))
    for t in (0, 1):
        only = model(X, 2, Book((A, replace(B, ids=B.ids + (42,), event_time=t))), replace(opts, budget=5))
        assert only.origins == ("a",)
        assert len(only.banks) == 1
        assert torch.allclose(only.hidden, model(X, 2, Book((A,)), replace(opts, budget=5)).hidden, atol=1e-5)


def test_baseline_regression_witness():
    baseline = V7.scratch(Base.tiny()).eval()

    def old(book):
        _, pool = baseline.build_index(book, "cpu")
        return baseline.start(book, pool)

    assert torch.equal(old(BOOK), old(Book((A,))))
    assert not torch.equal(baseline(X, 3, BOOK, Options(budget=1)).hidden, baseline(X, 3).hidden)


def test_pending_confirmation_and_context_recall(model):
    change = replace(A, uid="new", ids=(*A.ids[:-1], 70), event_time=1)
    pending = model(X, 3, Book((A, change)), OPT)
    assert all(t["pending"] == ("new",) for t in pending.trace)
    assert pending.origins == ("a",) and 70 not in pending.ids
    assert torch.allclose(pending.hidden, model(X, 3, Book((A,)), OPT).hidden, atol=1e-5)
    confirmed = model(X, 3, Book((A, change, replace(change, uid="repeat", event_time=2))), OPT)
    assert set(confirmed.origins) == {"new", "repeat"} and 25 not in confirmed.ids
    context = Book((replace(A, ids=(65, 99, *A.ids)), replace(change, ids=(66, 99, *change.ids))))
    assert model(X, 3, context, OPT).origins == ("new",)
    recall = model(torch.tensor([65, 20]), 1, context, OPT)
    assert recall.origins == ("a",) and recall.trace[0]["switches"][-1] == (65,)


def test_surprise_switch_and_restore():
    def event(p, uid, t, obj):
        return replace(p, uid=uid, event_time=t, ids=(*p.ids[:-1], obj))

    book = Book((A, B, event(A, "c", 1, 60), event(B, "d", 2, 61), event(A, "e", 3, 25), event(B, "f", 4, 28)))
    fork = resolve(book, range(4), (), 99)
    assert fork.active and fork.retained == (2, 3) and len(fork.branches) == 2
    old = resolve(book, range(6), (), 99)
    assert old.active == () and old.retained == (4, 5) and len(old.branches) == 2


def test_binding_and_independent_switches(model):
    for x, d, expected in [
        (X, "forward", [("a", 0, (25,)), ("b", 0, (28,))]),
        (torch.tensor([28]), "reverse", [("b", 1, (25,)), ("a", 1, (20,))]),
    ]:
        r = model(x, len(x) - 1, BOOK, replace(OPT, direction=d, rounds=6))
        assert [t["edge"] for t in r.trace if "edge" in t] == expected
        assert sum(bool(t["fetched"]) for t in r.trace) == 4
        assert expected[0][-1][0] in r.trace[1]["terms"]
    normal = model(X, 3, BOOK, OPT)
    for key in ("local", "working", "episodic", "evidence", "refine"):
        r = model(X, 3, BOOK, replace(OPT, **{key: False}))
        assert not torch.equal(normal.hidden, r.hidden)
        if key == "episodic":
            assert not r.banks and r.ids.numel()
        if key == "working":
            assert all(s is model.initial for s in r.slots)
    r = model(X, 3, BOOK, replace(OPT, select_pass="best", fixed_query=True))
    assert r.selection.count_nonzero() == 1
    assert all(t["terms"] == r.trace[0]["terms"] for t in r.trace)


@torch.no_grad()
def test_cache_and_causality(model):
    first = model(X[:3], 2, BOOK, OPT)
    full = model(X, 2, BOOK, OPT)
    cached = model(X, 2, BOOK, OPT, cache=first)
    torch.testing.assert_close(first.hidden, full.hidden[:3], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(full.hidden, cached.hidden, atol=1e-5, rtol=1e-4)
    assert torch.equal(model(X, 2, options=OPT).hidden[:2], full.hidden[:2])
    for x, book, options in [(X, Book(), OPT), (X + 1, BOOK, OPT), (X, BOOK, replace(OPT, local=False))]:
        with pytest.raises(ValueError):
            model(x, 2, book, options, cache=first)
    model.initial.add_(1)
    with pytest.raises(ValueError):
        model(X, 2, BOOK, OPT, cache=first)


@pytest.mark.parametrize("action", ["continue", "answer", "clarify", "abstain"])
def test_bounded_actions(model, action):
    def force(_, args, out):
        out = torch.zeros_like(out)
        out[..., ("continue", "answer", "clarify", "abstain").index(action)] = 1
        out[..., 4] = -1
        return out

    model.control.register_forward_hook(force)
    r = model(X, 2, BOOK, replace(OPT, adaptive=True))
    assert r.action == ("abstain" if action == "continue" else action)
    assert len(r.slots) == (4 if action == "continue" else 2)
    assert sum(bool(t["fetched"]) for t in r.trace) == 1


def test_span_boundaries_and_exact_likelihood(model):
    book = Book((replace(A, ids=(20, 21)), replace(B, ids=(20, 21))))
    assert len(spans(book, (0, 1), True)) == 2
    assert not spans(Book((replace(A, ids=(20, 272, 21, 1, 22)),)), (0,), True)
    r = model(X[:2], 0, book, OPT)
    p = model.probabilities(r)
    torch.testing.assert_close(p.sum(-1), torch.ones(2))
    gen, tok, span = model.decoder.routes(model, r, r.hidden, torch.arange(2))
    one = gen[:, [20, 21]].diagonal() + torch.stack([tok[0, ::2].sum(), tok[1, 1::2].sum()])
    expected = -torch.log(one.prod() + span[0].sum()) / 2
    torch.testing.assert_close(model.loss(r, X[:2], chunk=1), expected)
    masked = model.loss(r, torch.tensor([20, -100]))
    torch.testing.assert_close(masked, -one[0].log())
    with torch.no_grad():
        model.decoder.span_gate.weight.copy_(r.hidden[-1:] * 10)
        assert model.decoder.choose(model, r, 2) == ((20, 21), ("a", "b"))
        assert len(model.decoder.choose(model, r, 1)[0]) == 1
    assert not model(X, 3, book, replace(OPT, spans=False)).spans


def test_bridge_fetch_and_policy_controls(model, monkeypatch):
    from dev_slm_liquid.v7.search import Index

    # Deliberately partition the second record behind an observed bridge token.
    monkeypatch.setattr(Index, "fetch", lambda self, terms, q: (1,) if 25 in terms else (0,))
    guided = model(X, 3, BOOK, replace(OPT, direction="forward"))
    assert guided.trace[0]["fetched"] == ("a",)
    assert guided.trace[1]["fetched"] == ("b",)
    assert guided.trace[1]["edge"] == ("b", 0, (28,))
    fixed = model(X, 3, BOOK, replace(OPT, direction="forward", fixed_query=True))
    assert all(t["fetched"] == ("a",) for t in fixed.trace)
    prompt = torch.tensor([21, 22, 23, 24, 25, 22, 23])
    for policy in ("rows", "starts"):
        assisted = model(prompt, 6, options=replace(OPT, policy=policy, final_only=True))
        plain = model(prompt, 6, options=OPT)
        assert torch.equal(assisted.hidden[:-1], plain.hidden[:-1])
        assert not torch.equal(assisted.hidden[-1], plain.hidden[-1])


def test_protected_matcher_groups(model):
    lr = 1e-4
    ordinary, boosted = acquisition_groups(model, lr, boost=True, protect_reader=True)
    assert not model.tokens.weight.requires_grad and not model.private.key.weight.requires_grad
    assert model.core[0].gate.weight.requires_grad
    assert set(boosted["params"]) == set(model.matcher.parameters())
    assert boosted["lr"] == 2 * lr and boosted["weight_decay"] == 0.0
    assert not set(ordinary["params"]) & set(boosted["params"])
    assert set(acquisition_groups(model, lr)[0]["params"]) == set(model.parameters())


def test_schedule():
    rows = list(schedule(7101))
    assert sum(row.options.rounds for row in rows) == 4 * 2304
    assert rows == list(schedule(7101))
    assert rows[0].options.blend == rows[1535].options.blend == 0.75
    assert 0 < rows[1700].options.blend < 0.75
    assert all(row.options.policy == "learned" for row in rows[1919:])
    assert [i for i, row in enumerate(rows, 1) if row.readiness] == list(range(1344, 1441, 4))
    assert not any(row.remap_pairs for row in rows[288:])
    x = torch.zeros(8, 2, 3)
    mapped = apply_pairs(rows[0], x, x + 1)
    assert mapped.sum() == 24 and torch.equal(mapped[:, 0], mapped[:, 1])
    assert all(
        r.options.rounds == 4 and not r.remap_pairs and r.options.policy == "learned"
        for r in schedule(1, 24, variable=False, assist=False, remap=False)
    )


def test_library_correction_and_scope():
    tok = DevelopmentalTokenizer.train(["red|means|stop green|means|go"] * 6, vocab_size=1024)
    scope = Scope("lab", session="demo", time=2)
    record = Record("log", "light", "episodic", "red|means|stop", "guide", start=1)
    m = V71.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()
    with MemoryManager(tok) as db:
        commit(db, scope, [record])
        first = generate(m, db, scope, "red", steps=2)
        commit(db, scope, [replace(record, version=2, start=2, text="red|means|go")])
        with pytest.raises(ValueError):
            generate(m, db, scope, "red", expected_version=first.version)
        second = generate(m, db, scope, "red", steps=2)
        expected = Book.visible(db, scope).pages
        assert len(expected) == 1 and expected[0].uid.endswith(".log/light@2")
        assert second.trace[0]["retained"] == (expected[0].uid,)
        assert not generate(m, db, replace(scope, session="other"), "red").trace[0]["retained"]


def check_gradients(model, device):
    model = model.to(device)
    x = X.to(device)
    stamp = model.stamp()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        result = model(x, 1, BOOK, OPT)
        loss = model.loss(result, torch.tensor([-100, 20, 99, 40], device=device))
    loss.backward()
    assert torch.isfinite(loss) and stamp == model.stamp()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for layer in [
        model.local.step[0],
        model.private.key,
        model.binding.source,
        model.control[1],
        model.decoder.span_gate,
    ]:
        assert layer.weight.grad.abs().sum() > 0


def test_gradients(model):
    check_gradients(model, "cpu")


@pytest.mark.gpu
def test_cuda_gradients(model):
    check_gradients(model, "cuda")
