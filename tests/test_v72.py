"""Synthetic v7.2 contracts. No optimizer, historical files or sealed inputs required."""

from dataclasses import replace

import pytest
import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v71.export import restore as prior
from dev_slm_liquid.v72.catalog import Catalog, Codec
from dev_slm_liquid.v72.compare import greedy, summarize
from dev_slm_liquid.v72.decoder import openings, spans
from dev_slm_liquid.v72.export import restore, save_initial
from dev_slm_liquid.v72.model import V72
from dev_slm_liquid.v72.session import generate
from dev_slm_liquid.v72.spec import Options, Spec

A = Passage("a", (20, 99, 30, 99, 21), "fixture", 0)
B = Passage("b", (21, 99, 30, 99, 22), "fixture", 0)
C = Passage("c", (20, 99, 31, 99, 23), "fixture", 0)
D = Passage("d", (20, 99, 30, 99, 24), "fixture", 1)
BOOK = Book((A, B, C))
OPT = Options(separator=99)
X = torch.tensor([20, 30, 30])


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def model():
    return V72.scratch(Spec.tiny()).eval()


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        [
            "The button is blue. The lever is green. Blue means open. The blue button is open.",
            "button | color | blue button|color|green blue|means|open",
            "button color means The bird follows animals. What shape is the button?",
        ]
        * 20,
        vocab_size=1024,
    )


def test_ledger_and_export(tmp_path):
    assert Spec().count() == 100_000_000
    with torch.device("meta"):
        assert sum(p.numel() for p in V72().parameters()) == 100_000_000
    file = tmp_path / "m.pt"
    a = save_initial(file, Spec.tiny())
    b = restore(file)
    with pytest.raises(FileExistsError):
        save_initial(file, Spec.tiny())
    with pytest.raises(ValueError):
        prior(file)
    assert torch.equal(a.probabilities(a(X, 2, BOOK, OPT)), b.probabilities(b(X, 2, BOOK, OPT)))


@pytest.mark.parametrize("swap", [(1, 2), (1, 3), (2, 3)])
def test_decisions_are_identifiable_in_prediction_loss(model, swap):
    def score():
        r = model(X, 2, BOOK, OPT)
        targets = torch.tensor([-100, -100, openings(128)[0]])
        return model.probabilities(r), model.loss(r, targets)

    p, loss = score()
    order = list(range(11))
    i, j = swap
    order[i], order[j] = order[j], order[i]
    model.control.register_forward_hook(lambda _, args, out: out[..., order])
    other, new = score()
    assert torch.equal(p[:2], other[:2])
    assert not torch.equal(p[-1], other[-1]) and abs(float((loss - new).detach())) > 1e-7
    assert p[-1, 21] != other[-1, 21]  # ordinary answer outside either lexical anchor
    torch.testing.assert_close(loss, -p[-1, 126].log())
    torch.testing.assert_close(p.sum(-1), torch.ones(3))


def test_pending_excluded_before_ranking_even_with_one_record_budget(model):
    for budget in (5, 256):
        o = replace(OPT, budget=budget)
        a = model(X[:2], 1, Book((A,)), o)
        r = model(X[:2], 1, Book((D, A)), o)
        assert torch.equal(r.hidden, a.hidden) and torch.equal(r.slots[-1], a.slots[-1])
        assert torch.equal(model.probabilities(r), model.probabilities(a))
        assert all(t["pending"] == ("d",) and "d" not in t["candidates"] for t in r.trace)
        assert not r.support.sufficient
        assert model(X[:2], 1, Book((A, D)), replace(o, grounded=True)).action == "clarify"
    confirmed = model(X[:2], 1, Book((D, A, replace(D, uid="e", event_time=2))), OPT)
    assert set(confirmed.origins) == {"d", "e"} and confirmed.support.accepts((24,))


def test_independent_conflicts_and_context_recall():
    other = replace(B, uid="other", ids=(*B.ids[:-1], 28), event_time=2)
    codec = Codec(None, 99)
    catalog = Catalog(Book((A, B, D, other)), (20,), codec)
    assert catalog.book.pages == (A, B)
    assert set(catalog.pending) == {"d", "other"}
    left = replace(A, ids=(60, 99, *A.ids))
    right = replace(D, ids=(61, 99, *D.ids))
    book = Book((left, right))
    assert Catalog(book, (20,), codec).book.pages == (right,)
    assert Catalog(book, (60, 20), codec).book.pages == (left,)
    with pytest.raises(ValueError):
        Catalog(Book((replace(A, event_time=-1),)), (20,), codec)


def test_time_and_empty_pack_regressions(model):
    extra = replace(C, ids=(*C.ids[:-1], 27))

    def read(change):
        return model(X, 2, Book((A, change)), replace(OPT, evidence=False)).banks[(), (20,)][0]

    assert not torch.equal(read(extra), read(C))
    for opts in (replace(OPT, budget=1), replace(OPT, search=False), replace(OPT, episodic=False, evidence=False)):
        r = model(X, 2, BOOK, opts)
        assert not r.banks and not r.path and r.ids.numel() == 0
        assert torch.equal(model.probabilities(r), model.probabilities(model(X, 2, options=opts)))


def test_durable_scoped_replay_prior_to_search(tok, tmp_path):
    path = tmp_path / "journal"
    s = Scope("workshop", session="a", time=10)
    a = Record("lab", "button", "episodic", "The button is blue.", "log", start=1)
    b = replace(a, key="change", text="The button is green.", start=2)
    codec = Codec(tok, 365)

    def read(db, scope=s):
        return Catalog(Book.visible(db, scope), tuple(tok.encode("button")), codec)

    with MemoryManager(tok, path) as db:
        commit(db, s, [a, b])
        before = read(db)
        assert len(before.pending) == 1 and len(before.book.pages) == 1
    with MemoryManager(tok, path) as db:
        assert before.status == read(db).status
        assert not read(db, replace(s, session="b")).status
        assert not read(db, replace(s, time=1)).pending
        commit(db, s, [replace(a, version=2, text="The button is green.", start=3)])
        after = read(db)
        assert not after.pending and len(after.book.pages) == 1
        assert after.book.pages[0].uid.endswith("button@2")


def test_directed_order_repetition_reverse_and_snapshot(model):
    r = model(X, 2, BOOK, OPT)
    assert [h.source for h in r.path] == ["a", "b"]
    assert r.support.accepts((22,)) and not r.support.accepts((21,))
    assert r.selection.tolist() == [0, 1, 0, 0]
    one = model(X, 2, BOOK, replace(OPT, target_hop=1))
    assert one.selection.tolist() == [1, 0, 0, 0] and one.support.accepts((21,))
    alternate = model(torch.tensor([20, 31]), 1, BOOK, OPT)
    assert alternate.support.sources == ("c",)
    reverse = model(torch.tensor([22, 30, 30]), 2, BOOK, replace(OPT, direction="reverse"))
    assert reverse.support.accepts((20,))
    assert [h.reverse for h in reverse.path] == [1, 1]
    missing = model(X, 2, Book((A,)), replace(OPT, grounded=True))
    assert missing.action == "abstain" and missing.support.reason == "incomplete path"
    multi = model(X[:1], 0, BOOK, replace(OPT, grounded=True))
    assert multi.action == "clarify" and not multi.support.sufficient


def test_formats_and_subject_isolation(tok):
    net = V72.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()

    def run(texts, prompt="button"):
        x = torch.tensor(tok.encode(prompt, add_bos=True))
        book = Book(tuple(Passage(str(i), tuple(tok.encode(text)), "fixture", 0) for i, text in enumerate(texts)))
        return net(x, len(x) - 1, book, Options(separator=tok.encode("|")[0]), tokenizer=tok)

    for sep in ("|", " | "):
        r = run([sep.join(("button", "color", "blue")), sep.join(("blue", "means", "open"))])
        assert r.support.accepts(tok.encode("open"))
    r = run(["The button is blue.", "Blue means open.", "The lever is green."])
    assert len(r.banks) == 3 and r.support.accepts(tok.encode("open"))
    assert not run(["button|color|blue"], "What shape is the button?").support.sufficient
    assert not run(["The button is blue."], "What shape is the button?").support.sufficient
    speculative = run(["The bird follows animals."], "bird")
    assert not speculative.support.sufficient


def test_session_rejects_unsupported_generation(tok, monkeypatch):
    net = V72.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()
    scope = Scope("workshop", session="example", time=1)
    with MemoryManager(tok) as db:
        commit(db, scope, [Record("lab", "button", "episodic", "The button is blue.", "log", start=1)])
        for text, ok in (("green", False), ("blue", True)):
            monkeypatch.setattr(net.decoder, "choose", lambda *args: (tuple(tok.encode(text)), ()))
            r = generate(net, db, scope, "button", options=Options(grounded=True))
            assert r.verified == ok
            assert r.ids == (tok.encode(text) if ok else [])
            assert r.action == ("answer" if ok else "abstain")


def test_span_length_masks_and_probability(model):
    ids = tuple(range(40, 53))
    p = replace(A, ids=ids)
    book = Book((p, replace(B, ids=ids)))
    choices = spans(book, (0, 1), True)
    assert {len(seq) for _, _, seq, _ in choices} == set(range(2, 13))
    assert all(a // 13 == b // 13 for a, b, _, _ in choices)
    for c in [272, 1]:
        assert not spans(Book((replace(p, ids=(41, c, 42)),)), (0,), True)
    y = torch.tensor(ids[:12])
    r = model(y, 0, book, OPT)
    gen, single, span = model.decoder.routes(model, r, r.hidden, torch.arange(12))
    # Independent probability-space recurrence over all partitions.
    mass = [1.0]
    for j, t in enumerate(y):
        total = mass[-1] * (gen[j, t] + single[j, r.ids == t].sum())
        for k, (_, _, s, _) in enumerate(choices):
            if len(s) <= j + 1 and ids[j + 1 - len(s) : j + 1] == s:
                total = total + mass[-len(s)] * span[j + 1 - len(s), k]
        mass.append(total)
    torch.testing.assert_close(model.loss(r, y, chunk=3), -mass[-1].log() / 12)
    y[1:] = -100
    torch.testing.assert_close(model.loss(r, y), -(gen[0, 40] + single[0, r.ids == 40].sum()).log())


@torch.no_grad()
def test_cache_boundaries_and_comparison(model):
    first = model(X, 2, BOOK, OPT)
    longer = torch.cat([X, torch.tensor([23])])
    cached = model(longer, 2, BOOK, OPT, cache=first)
    full = model(longer, 2, BOOK, OPT)
    torch.testing.assert_close(cached.hidden, full.hidden, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(first.hidden, full.hidden[:3], atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError):
        model(longer, 2, replace(BOOK, revision=1), OPT, cache=first)
    words, ends = greedy(model, X[None], False)
    assert len(words) == len(ends) == 1
    p = dict(pairs=list(range(8)), strict=list(range(4)), first=16)
    result = summarize([p, p, p, dict(p, pairs=list(range(7)))])
    assert result == dict(first=64, paired=31, solved=[0], strict=[0])


def gradients(model, device):
    model.to(device)
    before = model.stamp()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        r = model(X.to(device), 0, BOOK, OPT)
        loss = model.loss(r, torch.tensor([20, 99, 30], device=device))
    loss.backward()
    assert torch.isfinite(loss) and before == model.stamp()
    for mod in [model.roles, model.verify_query, model.verify_key, model.binding.source, model.control[1]]:
        assert mod.weight.grad.abs().sum() > 0 and torch.isfinite(mod.weight.grad).all()


def test_cpu_gradients(model):
    gradients(model, "cpu")


@pytest.mark.gpu
def test_cuda_gradients(model):
    gradients(model, "cuda")
