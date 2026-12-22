"""Synthetic behavior contracts for all fifteen v7.4 changes. No optimizer update."""

from dataclasses import replace

import pytest
import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v72.catalog import Codec
from dev_slm_liquid.v73.export import restore as prior
from dev_slm_liquid.v74.curriculum import MIX, Development, Window, readiness
from dev_slm_liquid.v74.export import restore, save_initial
from dev_slm_liquid.v74.journal import Catalog
from dev_slm_liquid.v74.memory import Memory
from dev_slm_liquid.v74.model import V74
from dev_slm_liquid.v74.session import Stream, generate, memory_for
from dev_slm_liquid.v74.spec import Options, Spec
from dev_slm_liquid.v74.train import Trainer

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
    return V74.scratch(Spec.tiny()).eval()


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


def test_ledger_and_export(tmp_path):
    with torch.device("meta"):
        assert sum(p.numel() for p in V74().parameters()) == Spec().count() == 100_000_000
    path = tmp_path / "v74.pt"
    a = save_initial(path, Spec.tiny())
    with pytest.raises(FileExistsError):
        save_initial(path, Spec.tiny())
    with pytest.raises(ValueError):
        prior(path)
    b = restore(path)
    for data in (Book(), book(A, B)):
        assert torch.equal(a(X, 2, data, OPT).hidden, b(X, 2, data, OPT).hidden)


def test_path_guides_emission_and_loss(m):
    for end in [(22,), (22, 23, 24)]:
        data = book(A, (*B[:-1], *end))
        r = m(X, 2, data, OPT)
        off = m(X, 2, data, replace(OPT, path_copy=False))
        assert r.selection.tolist() == [0, 1, 0, 0] and r.support.accepts(end)
        assert m.probabilities(r)[-1, end[0]] > m.probabilities(off)[-1, end[0]]
        with torch.no_grad():
            assert m.decoder.choose(m, r, 8)[0] == end
        assert r.endpoint is not None and off.endpoint is None
        y = torch.tensor([-100, -100, end[0]])
        g = torch.autograd.grad(
            m.loss(r, y) if len(end) == 1 else -m.probabilities(r)[-1, end[0]].log(), m.features.emit_q.weight
        )[0]
        assert g.abs().sum() > 0
    assert m(X, 2, book(A), OPT).endpoint is None
    assert m(X, 2, book(A, B), replace(OPT, target_hop=1)).support.accepts((21,))


def test_copy_masks_conserve_probability(m):
    for ids in ((1, 3, 4), (1, 20, 3, 21, 22)):
        r = m(X, 2, book(ids), OPT)
        gen, single, span = m.decoder.routes(m, r, r.hidden, torch.arange(3))
        assert torch.all(single[:, r.ids < 16] == 0)
        torch.testing.assert_close(gen.sum(-1) + single.sum(-1) + span.sum(-1), torch.ones(3))
        assert all(min(row[2]) >= 16 for row in r.spans)
    unnamed = Book((Passage("", (20, 21), "anon"),))
    r = m(X, 2, unnamed, OPT)
    assert not r.spans and not m.decoder.routes(m, r, r.hidden, torch.arange(3))[1].any()


@torch.no_grad()
def test_persistence_append_revoke_and_scope(m):
    memory = Memory()

    def read(data, scope="one"):
        return m(X, 2, replace(data, scope=Scope("lab", session=scope)), OPT, memory=memory)

    first = read(book(A))
    snapshot = memory.current
    assert read(book(A)).banks and snapshot is memory.current and memory.writes == 1
    read(book(A, B))
    assert memory.writes == 2 and len(memory.current.banks) == 2
    read(book(A, B), "other")
    assert memory.writes == 4
    read(book(A))
    assert len(memory.current.banks) == 1 and torch.equal(first.hidden, read(book(A)).hidden)
    m.event.calibrate(torch.randn(128, 64))
    read(book(A))
    assert memory.writes == 6
    memory.clear()
    assert memory.current is None
    with torch.enable_grad(), pytest.raises(ValueError):
        read(book(A))


def test_complementary_revision_and_isolation():
    inverse = (20, 99, 32, 99, 23)
    changed = (*inverse[:-1], 21)
    assert journal(A, inverse, C).pending
    c = journal(A, inverse, C, changed)
    assert not c.pending and [p.ids for p in c.book.pages] == [C, changed]
    assert c.events[-1][0] == "complement"
    assert len(journal(A, inverse, C, changed, options=replace(OPT, complementary=False)).pending) == 2
    assert len(journal(A, (25, *inverse[1:]), C, (25, *changed[1:])).pending) == 2
    third = (20, 99, 33, 99, 26)
    cycle = journal(A, inverse, third, C, (*inverse[:-1], 26), (*third[:-1], 21))
    assert not cycle.pending and cycle.events[-1][-1] == 3


def test_beam_backtracks_and_mixed_direction(m):
    # A tied first hop prefers row zero, which has no outgoing edge.
    data = Book(tuple(replace(p, event_time=None) for p in book(C, A, B).pages))
    opts = replace(OPT, neural_binding=False, grounded=True)
    r = m(X, 2, data, opts)
    assert r.trace[0]["edge"][0] == "row000" and r.trace[1]["backtracks"] >= 1
    assert r.support.accepts((22,)) and r.support.sources == ("row001", "row002")
    assert not m(X, 2, data, replace(opts, branches=1)).support.sufficient
    mixed = book(A, (22, 99, 32, 99, 21))
    assert m(X, 2, mixed, replace(OPT, directions=("forward", "reverse"))).support.accepts((22,))
    assert not m(X, 2, mixed, OPT).support.sufficient
    both = Book((*data.pages, Passage("other", (23, 99, 32, 99, 24), "fixture")))
    assert m(X, 2, both, opts).action == "clarify"


@pytest.mark.parametrize(
    "name", ["depth", "cooperation", "adapter", "neural_binding", "liquid_search", "liquid_relation"]
)
def test_neural_controls_affect_predictions(m, name):
    data = book(A, B)
    r = m(X, 2, data, OPT)
    off = m(X, 2, data, replace(OPT, **{name: False}))
    assert not torch.equal(m.probabilities(r), m.probabilities(off))
    if name == "liquid_search":
        assert not torch.equal(r.trace[0]["query"], off.trace[0]["query"])


def test_previous_endpoint_reenters_bounded_decoder_pack(m, monkeypatch):
    from dev_slm_liquid.v7.search import Index

    calls = iter([(1,), (0,), (0,), (0,)])
    monkeypatch.setattr(Index, "fetch", lambda self, terms, q: next(calls))
    r = m(X, 2, book(A, B), replace(OPT, budget=5))
    assert r.trace[0]["packed"] == ("row001",)
    assert r.trace[1]["packed"] == ("row000",)
    assert r.trace[1]["decoder_pack"] == ("row001",)
    assert r.support.accepts((22,)) and r.endpoint is not None and len(r.ids) == 5


def test_neural_binding_without_verified_path(m):
    x = torch.tensor([45])
    a = m(x, 0, book(A, B), OPT)
    assert not a.support.sufficient and not a.path
    assert not torch.equal(a.hidden, m(x, 0, book(A, B), replace(OPT, neural_binding=False)).hidden)
    g = torch.autograd.grad(a.hidden[0, 0], [m.binding.source.weight, m.binding.direction.weight])
    assert all(t.abs().sum() > 0 for t in g)


def test_gradients_for_unpacked_and_learned_relevance(m):
    m.train()
    data = book(A, B, *[(40 + i, 99, 71, 99, 80 + i) for i in range(14)])
    opts = replace(OPT, budget=5, lexical=False)
    r = m(X, 2, data, opts)
    baseline = m(X, 2, data, replace(opts, late_interaction=False))
    assert not torch.equal(r.trace[0]["scores"], baseline.trace[0]["scores"])
    assert all(len(z["packed"]) == 1 for z in r.trace)
    pool = r.pools[0]
    loss = pool.likelihood(torch.tensor([22]), m.spec.vocab)
    grad, *keys = torch.autograd.grad(loss, [pool.scores, m.rk.weight, m.rq.weight, m.dk.weight, m.dq.weight])
    assert all(grad[pool.origins.index(uid)] < 0 for uid in ("row000", "row001"))
    assert all(t.abs().sum() > 0 for t in keys)


def test_developmental_integration(m, tmp_path):
    windows = {k: [Window((20, 31, 32, 22), 2, cues=(31, 32))] * n for k, n in MIX.items()}
    plan = Development(windows, 7101, steps=48, symbols=(45, 46))
    phase, rows = plan.batch(0, "cpu")
    assert len(rows) == 100 and sum(int(45 in x) for x, _, _, _ in rows) == 8 and plan.positions == 300
    assert phase.options.policy == "rows" and plan.phases[-1].options.coverage_scale == 0
    assert set(p.options.rounds for p in plan.phases) == {2, 4, 6}
    assert sum(p.readiness for p in plan.phases) > 0
    trainer = Trainer(m, boost=True)
    assert trainer.opts[1].param_groups[-1]["lr"] == 2 * trainer.lr
    assert readiness(m, windows["text"][:1], None)["count"] == 1 and m.training
    # Actual scheduled backward, combining opposite pairs and plain text.
    small = Development(
        {k: windows[k][:16] for k in ("text", "relations")}, 7101, steps=24, balanced=True, symbols=(45, 46)
    )
    record = trainer.developmental_batch(small)
    assert torch.isfinite(torch.tensor(record["loss"])) and trainer.targets == 32 and trainer.step == 0
    m.zero_grad(set_to_none=True)
    path = tmp_path / "runtime.pt"
    trainer.save(path, "demo", dict(batch=0))
    loaded, cursor = Trainer.load(path, "demo")
    assert loaded.targets == 32 and loaded.boost and loaded.step == 0 and cursor["batch"] == 0
    assert len(loaded.opts[1].param_groups) == 2
    with pytest.raises(ValueError):
        Development(dict(windows, replay=[]), 0)


def test_stream_preview_lexicon_and_revisions(tok):
    net = V74.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()
    scope = Scope("lab", session="one", time=3)
    opt = Options(grounded=True, separator=tok.encode("|")[0])
    with MemoryManager(tok) as db:
        commit(
            db,
            scope,
            [
                Record("lab", "a", "episodic", "Ada likes Ben.", "obs", start=1),
                Record("lexicon", "a", "semantic", "adores|family|likes", "dictionary"),
            ],
        )

        def ask(prompt, options=opt):
            return generate(net, db, scope, prompt, options=options)

        assert ask("Who adores Ben?").verified
        assert not ask("Who adores Ben?", replace(opt, families=False)).verified
        assert ask("Who does Ada adore?").verified
        assert not ask("Who likes Ada?").verified
        assert not generate(net, db, replace(scope, session="two"), "Who adores Ben?", options=opt).verified
        version = db.revision
        stream = Stream(db, scope, Record("lab", "b", "episodic", "", "obs", start=2))
        stream.feed("Ada ")
        stream.feed("likes")
        assert stream.preview(net).verified and db.revision == version
        stream.feed(" Ben.")
        stream.finish()
        assert db.revision == version + 1
        assert ask("Who likes Ben?").verified and len(memory_for(db).current.log) == 2
        with pytest.raises(ValueError):
            stream.finish()


@torch.no_grad()
def test_long_retention_interference_and_cache(m):
    memory = Memory()
    rows = book(A, *[(40 + i, 99, 32, 99, 80 + i) for i in range(12)])
    r = m(X, 2, rows, OPT, memory=memory)
    assert len(memory.current.log) == 13 and len(r.banks) <= 8
    single = next(iter(m(X, 2, book(A), OPT).banks.values()))
    target = memory.current.banks[(((), 0), (20,))]
    torch.testing.assert_close(single.matrix, target.matrix)
    longer = torch.cat((X, torch.tensor([42])))
    fresh = m(longer, 2, rows, OPT)
    cached = m(longer, 2, rows, OPT, cache=r)
    torch.testing.assert_close(cached.hidden, fresh.hidden, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(r.hidden, fresh.hidden[:3], atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError):
        m(longer, 2, book(B), OPT, cache=r)


@torch.no_grad()
def test_property_interference_control(m):
    rows = book(A, *[(20, 99, 40 + i, 99, 80 + i) for i in range(7)])
    tied = Book(tuple(replace(p, event_time=0) for p in rows.pages))

    def state(data, opts=OPT):
        return next(iter(m(X, 2, data, opts).banks.values()))

    first = state(book(A))
    key = first.addresses[(31,)]
    initial = key @ first.matrix
    protected = key @ state(tied).matrix
    plain = key @ state(tied, replace(OPT, protect_keys=False)).matrix
    assert (protected - initial).norm() < 0.01 * (plain - initial).norm()


@pytest.mark.gpu
def test_gpu(m):
    m.cuda().train()
    x = X.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r = m(x, 2, book(A, B), OPT)
        loss = m.loss(r, torch.tensor([-100, -100, 22], device="cuda"))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
