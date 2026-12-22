"""Independent development fixtures. Optimizer tests use disposable random models."""

from collections import Counter
from dataclasses import replace

import pytest
import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v72.catalog import Codec
from dev_slm_liquid.v74.export import restore as old
from dev_slm_liquid.v75.curriculum import MIX, Development, Window, matched_arms, readiness
from dev_slm_liquid.v75.export import restore, save_initial
from dev_slm_liquid.v75.journal import Catalog
from dev_slm_liquid.v75.memory import Memory
from dev_slm_liquid.v75.model import V75
from dev_slm_liquid.v75.session import generate
from dev_slm_liquid.v75.spec import Options, Spec
from dev_slm_liquid.v75.stability import validation
from dev_slm_liquid.v75.train import Trainer

X = torch.tensor([20, 31, 32])
A = (20, 99, 31, 99, 21)
B = (21, 99, 32, 99, 22)
C = (20, 99, 31, 99, 23)
D = (23, 99, 32, 99, 24)
OPT = Options(separator=99)


@pytest.fixture(scope="module", autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def net():
    return V75.scratch(Spec.tiny()).eval()


def pages(*rows, gap=None):
    return Book(
        tuple(Passage(str(i), row, "fixture", i * gap if gap is not None else None) for i, row in enumerate(rows))
    )


def test_checkpoint_is_separate(tmp_path):
    with torch.device("meta"):
        assert sum(p.numel() for p in V75().parameters()) == 100_000_000
    path = tmp_path / "new.pt"
    a = save_initial(path, Spec.tiny())
    with pytest.raises(FileExistsError):
        save_initial(path, Spec.tiny())
    with pytest.raises(ValueError):
        old(path)
    b = restore(path)
    assert torch.equal(a(X, 2).hidden, b(X, 2).hidden)


@torch.no_grad()
def test_competing_unseen_branch_veto(net):
    # This record fits by itself. Its continuation can never fit beside the other three.
    long = (*D, *([24] * 19))
    data = pages(A, C, B, long)
    r = net(X, 2, data, replace(OPT, grounded=True, budget=24, neural_binding=False))
    assert all("3" not in t["packed"] for t in r.trace)
    assert r.action == "clarify" and not r.support.sufficient and r.endpoint is None
    assert net(X, 2, pages(A, C, B), OPT).support.accepts((22,))
    assert net(X, 2, pages(A, C, B, (*D[:4], 22)), OPT).support.accepts((22,))


@torch.no_grad()
def test_predicate_and_proposed_reply():
    tok = DevelopmentalTokenizer.train(
        [
            "Ada is in Rome. Ada lives in Paris. Ada likes Ben. Who is liked by Ada? "
            "Where does Ada live? Where is Ada? Ada likes Cal."
        ]
        * 14,
        vocab_size=1024,
    )
    m = V75.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()
    scope = Scope("test", session="one", time=5)
    with MemoryManager(tok) as db:

        def ask(prompt, **kwargs):
            return generate(m, db, scope, prompt, options=Options(grounded=True, **kwargs))

        commit(db, scope, [Record("obs", "1", "semantic", "Ada is in Rome.", "test")])
        assert not ask("Where does Ada live?").verified
        assert tok.decode(ask("Where is Ada?").ids) == "Rome"
        commit(
            db,
            scope,
            [
                Record("obs", "2", "semantic", "Ada lives in Paris.", "test"),
                Record("obs", "3", "semantic", "Ada likes Ben.", "test"),
            ],
        )
        assert tok.decode(ask("Where does Ada live?").ids) == "Paris"
        assert tok.decode(ask("Who is liked by Ada?").ids) == "Ben"
        r = ask("Where is Ada?", path_copy=False)
        assert r.sufficient and r.proposed and (r.verified or not r.ids)
        assert not ask("Where is Ada?", traversal=False).verified
        assert not generate(
            m, db, replace(scope, world="other"), "Where is Ada?", options=Options(grounded=True)
        ).verified


def test_typed_revision_and_retention():
    rows = pages(A, (20, 99, 32, 99, 23), C, (20, 99, 32, 99, 21), gap=1)

    def journal(opts):
        return Catalog(rows, (20,), Codec(None, 99), opts)

    assert len(journal(OPT).pending) == 2
    coupled = replace(OPT, coupled=(((31,), (32,)),))
    assert not journal(coupled).pending
    assert journal(coupled).events[-1][0] == "complement"
    assert len(journal(replace(coupled, complementary=False)).pending) == 2
    multi = journal(replace(OPT, multiple=((31,),)))
    assert multi.alternatives[(0, (20,), (31,))] == {(21,), (23,)}
    with pytest.raises(ValueError):
        replace(coupled, multiple=((31,),))


@pytest.mark.parametrize("reverse", [False, True])
def test_retrieval_credit(net, reverse):
    data = pages(A, B, (50, 99, 60, 99, 22), (20, 99, 61, 99, 22), (50, 99, 31, 99, 20))
    prompt = torch.tensor([22, 32, 31]) if reverse else X
    cfg = replace(OPT, direction="reverse" if reverse else "forward", budget=5, lexical=False)
    r = net.train()(prompt, 2, data, cfg)
    y = torch.tensor([20 if reverse else 22])
    for pool in r.pools:
        g = torch.autograd.grad(pool.likelihood(y, 128), pool.scores)[0]
        assert all(float(v) < 0 if i in ("0", "1") else float(v) > 0 for i, v in zip(pool.origins, g, strict=True))
        assert pool.likelihood(torch.tensor([60, int(y[0])]), 128) == 0
    assert not net(prompt, 2, data, replace(cfg, retrieval_grad=False)).pools
    # Hidden competing endpoint is outside the training pack budget.
    long = (*D, *([24] * 19))
    hidden = net(X, 2, pages(A, B, C, long), replace(OPT, budget=5))
    assert hidden.pools[0].likelihood(torch.tensor([22]), 128) == 0
    ambiguous = net(X, 2, pages(A, B, C, D), OPT)
    assert ambiguous.pools[0].likelihood(torch.tensor([22]), 128) == 0


@torch.no_grad()
def test_reasoning_controls(net):
    data = pages(A, B, gap=1)
    r = net(X, 2, data, OPT)
    assert r.endpoint and r.support.accepts((22,))
    soft = net(X, 2, data, replace(OPT, traversal=False))
    assert not soft.support.sufficient and soft.endpoint is None and soft.ids.numel()
    ablated = net(X, 2, data, replace(OPT, traversal=False, neural_binding=False))
    assert not torch.equal(soft.hidden, ablated.hidden)
    assert not net(X, 2, Book(), OPT).banks


@torch.no_grad()
def test_cache_capacity_cold_replay_and_aging(net):
    memory = Memory()
    opts = replace(OPT, history=4)
    data = pages(A, *[(40 + i, 99, 31, 99, 25) for i in range(20)], gap=1)
    for hit in [False, True]:
        r = net(X, 2, data, opts, memory=memory)
        assert r.trace[0]["index_hit"] is hit
        assert memory.writes == 4 and len(memory.current.log) == 4
        assert (r.trace[0]["regime"], (20,)) in memory.current.banks
    assert not net(X, 2, replace(data, revision=1), opts, memory=memory).trace[0]["index_hit"]
    state = next(iter(net(X, 2, pages(A, gap=0), OPT).banks.values()))
    k = state.addresses[(31,)]

    def retained(gap):
        b = pages(A, (20, 99, 33, 99, 27), gap=gap)
        s = next(iter(net(X, 2, b, OPT).banks.values()))
        return (k @ s.matrix).norm() / (k @ state.matrix).norm()

    assert retained(0) > 0.99 and retained(16) < retained(1) < retained(0)
    net(X, 2, Book(), opts, memory=memory)
    assert memory.current is None and memory.index_entry is None


def sources(width=512):
    w = Window(tuple([20, 31] + [32] * (width - 1)), 1, cues=(20,))
    return {k: [w] * n for k, n in MIX.items()}


def test_matched_budgets_and_starts():
    src = sources()
    arms = matched_arms(src, 7101, steps=48, symbols=(45,))
    assert len({a.identity for a in arms.values()}) == 4
    for a in arms.values():
        assert a.positions == 16384 and a.targets == 16352
        for cursor in (0, 1, 24, 47):
            phase, batch = a.batch(cursor, "cpu")
            assert sum(len(x) for x, *_ in batch) == 16384
            assert sum(int((y != -100).sum()) for _, y, _, _ in batch) == 16352
            assert sum(int(x[0] == 45) for x, *_ in batch) == 2 * len(phase.remap_pairs)
    for key in ("starts", "rows", "learned"):
        a = arms[key]
        assert a.phases[0].options.policy == key and a.phases[-1].options.policy == "learned"
        assert Counter(k for i in range(25) for k, _ in a.layout(i)) == Counter({k: n * 8 for k, n in MIX.items()})
    with pytest.raises(ValueError):
        Development(src, 1, positions=16383)
    src["text"][0] = replace(src["text"][0], boundary=2)
    with pytest.raises(ValueError):
        Development(src, 1)
    with pytest.raises(ValueError):
        Window((20, 31, 32), 1, pages(A)).episode("cpu")


def test_optimizer_and_panel(net):
    src = sources(4)
    stream = Development(src, 3, steps=24, symbols=(46,), positions=16, intervention="starts")
    trainer = Trainer(net)
    report = trainer.developmental_batch(stream)
    assert report["targets"] == 12 and trainer.positions == 16 and report["options"]["policy"] == "starts"
    assert report["identity"] == stream.identity
    panel = readiness(net, [Window((21, 30, 40), 1)], None)
    assert panel["count"] == 1 and panel["unaided_exact"] in (0, 1) and net.training


def test_disposable_resume():
    result = validation(None, Spec.tiny(), "cpu", sustained=2)
    assert result["exact_next_ema"] and result["exact_next_parameters"] and result["resumed_relative_error"] == 0


@pytest.mark.gpu
def test_bf16(net):
    m = net.cuda().train()
    x = X.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        conflict = m(x, 2, pages(A, B, C, gap=1), OPT)
        assert conflict.endpoint is None and not conflict.support.sufficient
        r = m(x, 2, pages(A, B, (26, 99, 31, 99, 23), gap=1), OPT)
        loss = m.loss(r, torch.tensor([-100, -100, 22], device=x.device))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@torch.no_grad()
def test_numeric_address_priority(net):
    data = pages(A, *[(20, 40 + i, 99, 31, 99, 25) for i in range(55)])
    r = net(X[:2], 1, data, OPT)
    assert r.trace[0]["exact"] == ("0",) and r.support.accepts((21,))
    assert not net(X[:2], 1, data, replace(OPT, lexical=False)).trace[0]["exact"]


@torch.no_grad()
def test_ambiguous_predicate_segmentation(net):
    short = pages(A, B, (20, 99, 31, 32, 99, 27))
    assert not net(X, 2, short, OPT).support.sufficient


def test_stream_identity_survives_restart(net, tmp_path):
    src = sources(4)

    def arm(policy):
        return Development(src, 3, steps=24, symbols=(46,), positions=16, intervention=policy)

    trainer = Trainer(net)
    stream = arm("starts")
    trainer.developmental_batch(stream)
    trainer.update()
    path = tmp_path / "restart.pt"
    trainer.save(path, "fixture", 1)
    resumed, cursor = Trainer.load(path, "fixture")
    assert cursor == 1
    with pytest.raises(ValueError, match="stream changed"):
        resumed.developmental_batch(arm("rows"))
    report = resumed.developmental_batch(arm("starts"))
    assert report["step"] == cursor and resumed.positions == 32 and resumed.targets == 24


def test_per_start_weight_law_and_withdrawal():
    from dev_slm_liquid.v7.policies import weights

    stream = Development(sources(4), 3, steps=24, symbols=(46,), positions=16, intervention="starts")
    phase, _ = stream.batch(0, "cpu")
    ids = torch.tensor([[20, 31, 32, 44, 20, 31, 32, 45, 21, 31, 32, 46, 31, 32]])
    starts = weights(ids, phase.options.policy)[0, -1]
    assert torch.allclose(starts[[3, 7, 11]], torch.tensor([0.25, 0.25, 0.5]))
    rows = weights(ids, "rows")[0, -1]
    assert torch.allclose(rows[[3, 7, 11]], torch.ones(3) / 3)
    assert stream.phases[-1].options.blend == 0
