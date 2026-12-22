"""v7.3 independent interventions and regression tests. Never call optimizer.step."""

from dataclasses import replace

import pytest
import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v71.curriculum import schedule as legacy
from dev_slm_liquid.v72.catalog import Codec
from dev_slm_liquid.v72.export import restore as v72
from dev_slm_liquid.v72.model import V72
from dev_slm_liquid.v73.curriculum import schedule
from dev_slm_liquid.v73.export import restore, save_initial
from dev_slm_liquid.v73.journal import Catalog
from dev_slm_liquid.v73.model import V73
from dev_slm_liquid.v73.session import generate
from dev_slm_liquid.v73.spec import Options, Spec
from dev_slm_liquid.v73.train import Trainer

A = (20, 99, 31, 99, 21)
B = (21, 99, 32, 99, 22)
C = (20, 99, 31, 99, 23)
X = torch.tensor([20, 31, 32])
OPT = Options(separator=99)


def book(*items):
    return Book(tuple(Passage(f"row{i:03}", row, "fixture", i) for i, row in enumerate(items)))


def journal(*rows, options=OPT):
    return Catalog(book(*rows), (20,), Codec(None, 99), options)


@pytest.fixture(scope="module", autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def m():
    return V73.scratch(Spec.tiny()).eval()


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        [
            "Ada likes Ben. Who likes Ada? Who likes Ben? Who does Ada like?",
            "The button is blue. Blue means open. The lever is green. button color means",
            "button|color|blue button | color | green blue|means|open",
        ]
        * 12,
        vocab_size=1024,
    )


def test_count_shared_initialization_and_export(m, tmp_path):
    assert Spec().count() == 100_000_000
    with torch.device("meta"):
        assert sum(p.numel() for p in V73().parameters()) == 100_000_000
    for (a, p), (b, q) in zip(m.named_parameters(), V72.scratch(Spec.tiny()).named_parameters(), strict=True):
        assert a == b and torch.equal(p, q)
    path = tmp_path / "m.pt"
    save_initial(path, Spec.tiny())
    with pytest.raises(FileExistsError):
        save_initial(path, Spec.tiny())
    with pytest.raises(ValueError):
        v72(path)
    restored = restore(path)
    assert torch.equal(restored.event.thresholds, m.event.thresholds)
    for b in (Book(), book(A, B)):
        assert torch.equal(m(X, 2, b, OPT).hidden, restored(X, 2, b, OPT).hidden)


def test_regulation_controls_and_calibration(m):
    def check(**opts):
        r = m(X[:2], 1, book(*([A] * 8)), replace(OPT, **opts))
        return next(iter(r.banks.values())), r.trace[0]["liquid"]

    state, trace = check()
    assert state.trace.a.max() > 0 and state.trace.d.max() > 0 and trace["min_gain"] < 1
    for key in ("habituation", "desensitization", "liquid_write", "retention"):
        assert not torch.equal(check(**{key: False})[0].matrix, state.matrix)
    assert check(habituation=False, desensitization=False)[1]["min_gain"] == 1
    assert torch.all(m.event.thresholds[1:] >= m.event.thresholds[:-1])
    with pytest.raises(ValueError):
        m.event.calibrate(torch.zeros(32, 64))


def test_clock_controls_and_matrix_gradient(m):
    def state(t):
        a, b = book(A, (20, 99, 32, 99, 24)).pages
        r = m(X[:1], 0, Book((a, replace(b, event_time=t))), OPT)
        return next(iter(r.banks.values()))

    same, late = state(0), state(64)
    first = next(iter(m(X[:1], 0, book(A), OPT).banks.values()))
    assert not torch.equal(first.matrix, same.matrix) and not torch.equal(first.h, same.h)
    assert not torch.equal(same.matrix, late.matrix)
    g = torch.autograd.grad(late.matrix.square().sum(), [m.event.rate.weight, m.event.h.weight])
    assert all(t.abs().sum() > 0 for t in g)
    with pytest.raises(ValueError):
        state(-1)


def test_probe_isolation_rollback_split_and_reuse(m):
    old = [A] * 8
    probe = journal(*old, C, C)
    assert len(probe.pending) == 2 and len(probe.book.pages) == 8
    timeline = probe.timelines[()]
    speculative = next(iter(timeline.pending.values())).candidate
    assert speculative.rows != timeline.current.rows and len(timeline.slots) == 1
    for rows, decision in [([C, A], "rollback"), ([C] * 3, "split"), ([C] * 8 + [A] * 3, "restore")]:
        c = journal(*old, *rows)
        assert c.events[-1][0] == decision and not c.pending
    assert journal(*old, C, C, C).context == ((), 1)
    assert journal(*old, *([C] * 8), A, A, A).context == ((), 0)
    assert journal(*old, *([C] * 8), A, A, A, options=replace(OPT, restoration=False)).context == ((), 2)
    assert journal(*old, C, C, C, options=replace(OPT, discovery=False)).context == ((), 0)
    assert not journal(*old, C, C, options=replace(OPT, surprise=False)).pending
    assert not journal(*old, C, C, options=replace(OPT, speculation=False)).pending
    pending = m(X[:2], 1, book(*old, C, C), replace(OPT, grounded=True))
    assert pending.action == "clarify"
    assert torch.equal(pending.hidden, m(X[:2], 1, book(*old), OPT).hidden)


def test_unrelated_conflicts_corrections_and_explicit_context():
    c = journal(A, B, C, (*B[:-1], 55))
    assert len(c.pending) == 2 and len(c.book.pages) == 2
    rows = book(A, C, C).pages
    revised = Book((*rows[:2], replace(rows[2], uid="new@2")))
    c = Catalog(revised, (20,), Codec(None, 99), OPT)
    assert not c.pending and [p.uid for p in c.book.pages] == ["new@2"]
    explicit = book((70, 99, *A), (71, 99, *C))
    c = Catalog(explicit, (70, 20), Codec(None, 99), OPT)
    assert c.book.pages == (explicit.pages[0],)


def test_soft_prototypes_can_be_ablated(m):
    data = book(A, B, (24, 99, 35, 99, 29))
    r = m(X, 2, data, OPT)
    info = r.trace[0]["liquid"]
    assert info["prototypes"] >= 2 and (info["context_weights"] > 0).all()
    torch.testing.assert_close(info["context_weights"].sum(), torch.tensor(1.0))
    hard = m(X, 2, data, replace(OPT, soft_context=False))
    assert hard.trace[0]["liquid"]["context_weights"].count_nonzero() == 1
    assert not torch.equal(hard.hidden, r.hidden)
    assert m(X, 2, data, replace(OPT, prototypes=False)).trace[0]["liquid"]["prototypes"] == 0


def test_expiry_and_semantic_context():
    c = journal(A, C, *([B] * 8))
    assert not c.pending and c.events[-1][0] == "expired"
    rows = book((70, 99, *A), (71, 99, *C)).pages
    data = Book(tuple(replace(p, event_time=None) for p in rows))
    for i, ctx in enumerate((70, 71)):
        active = Catalog(data, (ctx, 20), Codec(None, 99), OPT)
        assert active.book.pages == (data.pages[i],)
        assert active.status[data.pages[1 - i].uid] == "inactive"


def test_second_search_needs_observed_bridge(m, monkeypatch):
    from dev_slm_liquid.v7.search import Index

    monkeypatch.setattr(Index, "fetch", lambda self, terms, q: (1,) if 21 in terms else (0,))
    rows = book(A, B)
    r = m(X, 2, rows, OPT)
    assert r.trace[0]["fetched"] == ("row000",) and r.trace[1]["fetched"] == ("row001",)
    assert r.support.accepts((22,))
    fixed = m(X, 2, rows, replace(OPT, fixed_query=True, grounded=True))
    assert fixed.action == "abstain" and not fixed.support.sufficient


def test_unqualified_anchor_ambiguity_even_outside_pack(m):
    data = book(A, (20, 99, 32, 99, 25))
    opts = replace(OPT, budget=5, grounded=True)
    assert m(X[:1], 0, data, opts).action == "clarify"
    assert m(X[:2], 1, data, opts).support.accepts((21,))


def test_auxiliary_reaches_neural_keys_without_expanding_reader(m):
    data = book(A, B, (38, 99, 33, 99, 24, 25), *[(40 + i, 99, 71, 99, 80 + i) for i in range(12)])
    m.train()
    r = m(X, 2, data, replace(OPT, budget=5))
    assert r.pools and "row002" in r.trace[0]["candidates"]
    assert all("row002" not in p.origins for p in r.pools)
    aux = r.pools[0].likelihood(torch.tensor([22]), m.spec.vocab)
    keys = [mod.weight for mod in (m.dq, m.dk, m.rq, m.rk)]
    assert all(g.abs().sum() > 0 and torch.isfinite(g).all() for g in torch.autograd.grad(aux, keys))
    assert len(r.ids) == 5


@pytest.mark.parametrize("depth", [2, 4, 6])
@torch.no_grad()
def test_read_controls_and_cache(m, depth):
    x = torch.tensor([21, 22, 23, 24, 25, 22, 23])
    opts = replace(OPT, rounds=depth)
    base = m(x, 6, options=opts)
    for policy in ("rows", "starts"):
        r = m(x, 6, options=replace(opts, policy=policy, final_only=True))
        assert torch.equal(r.hidden[:-1], base.hidden[:-1]) and not torch.equal(r.hidden[-1], base.hidden[-1])
    y = torch.cat([x, X])
    cached = m(y, 6, options=opts, cache=base)
    torch.testing.assert_close(cached.hidden, m(y, 6, options=opts).hidden, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "question,answer",
    [
        ("Who likes Ben?", "Ada"),
        ("Who likes Ada?", None),
        ("Who does Ada like?", "Ben"),
        ("Who does Ben like?", None),
        ("Ada likes", "Ben"),
        ("Ben likes", None),
    ],
)
def test_argument_direction(tok, question, answer):
    net = V73.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()
    b = book(tuple(tok.encode("Ada likes Ben.")))
    x = torch.tensor(tok.encode(question, add_bos=True))
    r = net(x, len(x) - 1, b, Options(grounded=True), tokenizer=tok)
    if answer:
        assert r.support.accepts(tok.encode(answer))
        other = "forward" if r.path[0].reverse else "reverse"
        if question.startswith("Who"):
            assert not net(x, len(x) - 1, b, Options(direction=other), tokenizer=tok).support.sufficient
    else:
        assert not r.support.sufficient and r.action == "abstain"


def test_session_grounding_and_prose(tok, tmp_path, monkeypatch):
    net = V73.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()
    s = Scope("lab", session="one", time=2)
    path = tmp_path / "db"
    with MemoryManager(tok, path) as db:
        commit(
            db,
            s,
            [
                Record("lab", "a", "episodic", "The button is blue.", "fixture", start=1),
                Record("lab", "b", "procedural", "Blue means open.", "fixture", start=2),
            ],
        )
        version = Book.visible(db, s).version
    with MemoryManager(tok, path) as db:
        for text, expected in (("green", False), ("open", True)):
            monkeypatch.setattr(net.decoder, "choose", lambda *args: (tuple(tok.encode(text)), ()))
            r = generate(net, db, s, "button", options=Options(grounded=True), expected_version=version)
            assert r.verified == expected and bool(r.ids) == expected
        assert not Book.visible(db, replace(s, session="two")).pages


def test_semantic_conflict_even_when_one_record_fits(m):
    b = Book(tuple(replace(p, event_time=None) for p in book(A, C).pages))
    for budget in (5, 256):
        r = m(X[:2], 1, b, replace(OPT, grounded=True, budget=budget))
        assert not r.support.sufficient and r.action == "clarify"


def test_cache_no_leakage_and_hop(m):
    with torch.no_grad():
        first = m(X, 2, book(A, B), OPT)
        assert first.support.accepts((22,)) and first.selection.tolist() == [0, 1, 0, 0]
        assert m(X, 2, book(A, B), replace(OPT, target_hop=1)).support.accepts((21,))
        y = torch.tensor([20, 31, 32, 24])
        full = m(y, 2, book(A, B), OPT)
        torch.testing.assert_close(first.hidden, full.hidden[:3], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(full.hidden, m(y, 2, book(A, B), OPT, cache=first).hidden, atol=1e-5, rtol=1e-4)
        with pytest.raises(ValueError):
            m(y, 2, book(A, C), OPT, cache=first)
        m.event.calibrate(torch.randn(64, 64))
        with pytest.raises(ValueError):
            m(y, 2, book(A, B), OPT, cache=first)
        for opt in (replace(OPT, budget=1), replace(OPT, search=False)):
            assert torch.equal(m(X, 2, book(A, B), opt).hidden, m(X, 2, Book(), opt).hidden)


def test_learning_pool_exploration_and_hard_budget(m):
    data = book(A, B, *[(40 + i, 99, 71, 99, 80 + i) for i in range(16)])
    opts = replace(OPT, budget=5)
    m.train()
    r = m(X, 2, data, opts)
    assert len(r.pools) == 4 and all(len(t["packed"]) == 1 for t in r.trace)
    assert all(i in t["candidates"] for t in r.trace for i in ("row000", "row001"))
    y = torch.tensor([-100, -100, 22])
    grad = torch.autograd.grad(m.loss(r, y), [pool.scores for pool in r.pools])
    for g, t in zip(grad, r.trace, strict=True):
        assert all(g[t["candidates"].index(i)] < 0 for i in ("row000", "row001"))
    plain = m(X, 2, data, replace(opts, retrieval_grad=False))
    assert not plain.pools and torch.equal(r.hidden, plain.hidden)
    assert not m(X, 2, data, replace(opts, budget=1)).pools
    explored = m(X, 2, data, replace(opts, budget=40, explore=True))
    assert (
        explored.trace[0]["exploration"] in explored.origins
        or explored.trace[0]["exploration"] in explored.trace[0]["packed"]
    )
    assert not m.eval()(X, 2, data, opts).pools


def test_training_interface_without_step(m, tmp_path):
    runtime = Trainer(m)
    for opt in (None, next(legacy(7101)).options, next(schedule(7101, options=OPT)).options):
        loss = runtime.microbatch([(X, torch.tensor([-100, -100, 22]), 2, book(A, B))], opt)
        assert torch.isfinite(torch.tensor(loss)) and runtime.step == 0
        m.zero_grad(set_to_none=True)
    snapshot = tmp_path / "state.pt"
    runtime.save(snapshot, "demo", dict(index=3))
    restored, cursor = Trainer.load(snapshot, "demo")
    assert cursor == dict(index=3) and restored.targets == 3 and restored.step == 0
    assert torch.equal(restored.model(X, 2, book(A, B), OPT).hidden, m(X, 2, book(A, B), OPT).hidden)
    with pytest.raises(ValueError):
        Trainer.load(snapshot, "different")


@pytest.mark.gpu
def test_gpu(m):
    m.cuda().train()
    x = X.cuda()
    before = m.stamp()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r = m(x, 0, book(A, B), OPT)
        loss = m.loss(r, torch.tensor([20, 99, 31], device="cuda"))
    loss.backward()
    assert torch.isfinite(loss) and before == m.stamp()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
