"""v7.6 behavior and differentiation contracts. No optimizer steps."""

from dataclasses import replace

import pytest
import torch

from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v75.export import restore as prior
from dev_slm_liquid.v76.curriculum import MIX, Window, matched_arms
from dev_slm_liquid.v76.diagnostics import ask, book, interventions, read
from dev_slm_liquid.v76.export import restore, save_initial
from dev_slm_liquid.v76.model import V76
from dev_slm_liquid.v76.spec import HEADS, Options, Spec

Q = "is press temperature above press limit?"
ROWS = ["press|temperature|85", "press|limit|70"]
NESTED = "is the sum of north count and south count above depot limit?"
PARTS = ["north|count|12", "south|count|9", "depot|limit|19"]


@pytest.fixture(scope="module", autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        [
            Q,
            *ROWS,
            NESTED,
            *PARTS,
            "combine isolate below above equal yes no true false difference sum of press temperature and press limit",
            "machine a uses cartridge b cooling requires cooling above available unavailable",
            "Ada is in Rome. Ada is located in Paris. Where is Ada?",
        ]
        * 12,
        vocab_size=1024,
    )


@pytest.fixture
def net(tok):
    return V76.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()


def test_export_and_ledger(tmp_path):
    with torch.device("meta"):
        assert sum(p.numel() for p in V76().parameters()) == Spec().count() == 100_000_000
    assert Spec().ledger()["executive"] == 786432
    path = tmp_path / "initial.pt"
    original = save_initial(path, Spec.tiny())
    loaded = restore(path)
    with pytest.raises(ValueError):
        prior(path)
    with pytest.raises(FileExistsError):
        save_initial(path, Spec.tiny())
    x = torch.tensor([20, 31, 32])
    assert torch.equal(original(x, 2).hidden, loaded(x, 2).hidden)
    with pytest.raises(ValueError):
        Options(disabled=("unknown",))
    with pytest.raises(ValueError):
        Options(program_prior=-1)


@pytest.mark.parametrize(
    "prompt,expected",
    [
        (Q, "yes"),
        (Q.replace("above", "below"), "no"),
        ("sum of press temperature and press limit", "155"),
        ("difference of press temperature and press limit", "15"),
    ],
)
def test_derived_without_pointer(net, tok, prompt, expected):
    r = ask(net, tok, prompt, ROWS, path_copy=False, steps=12, program_prior=1.0)
    assert r.verified and tok.decode(r.ids) == expected and r.reason == "derived"
    assert all(len(group) == 2 for group in r.sources)
    assert all(expected not in row for row in ROWS)
    assert not ask(net, tok, prompt, ROWS, composition=False).verified


def test_decimal_and_conflict(net, tok):
    rows = ["press|temperature|.5", "press|limit|1"]
    r = ask(net, tok, Q, rows, program_prior=1.0)
    assert r.verified and tok.decode(r.ids) == "no"
    assert not ask(net, tok, Q, rows + ["press|temperature|5"], program_prior=1.0).verified


def test_conditional_rule_and_nested_comparison(net, tok):
    lines = ["machine a|uses|cartridge b", "cartridge b|requires cooling above|70", "machine a|temperature|85"]
    q = "does machine a satisfy the cooling rule?"
    for availability, answer in [("available", "yes"), ("unavailable", "no")]:
        r = ask(net, tok, q, [*lines, "machine a|cooling|" + availability], program_prior=1.0)
        assert r.verified and tok.decode(r.ids) == answer
        assert len(r.sources[0]) == 4
    missing = ask(net, tok, q, lines)
    assert not missing.verified and "cooling" in missing.request
    assert tok.decode(ask(net, tok, NESTED, PARTS, program_prior=1.0).ids) == "yes"
    assert tok.decode(ask(net, tok, NESTED, [*PARTS[:2], "depot|limit|21"], program_prior=1.0).ids) == "no"


def test_causal_interventions(net, tok):
    checks = interventions(net, tok)
    assert set(checks) == set(HEADS)
    for head, key in [
        ("relation", "edge"),
        ("query", "candidates"),
        ("operation", "operator"),
        ("hypothesis", "hypothesis"),
        ("missing", "request"),
        ("decompose", "computed"),
        ("synthesis", "proposed"),
    ]:
        a, b = checks[head]
        assert a[key] != b[key], head
    for head in ("operation", "hypothesis", "synthesis"):
        assert not checks[head][1]["verified"] and not checks[head][1]["reply"]
    assert all(r["verified"] for r in checks["decompose"])
    assert all(not h._forward_hooks for h in net.executive.heads.values())


def test_fail_closed(net, tok):
    for lines in ([], ROWS[:1], [*ROWS, "press|limit|95"], [ROWS[0], "press|limit|unknown"]):
        r = ask(net, tok, Q, lines)
        assert not r.ids and not r.verified
    r = ask(net, tok, Q, ROWS[:1])
    assert r.action == "clarify" and "press limit" in r.request
    assert not ask(net, tok, Q, ROWS, budget=1).verified
    assert not ask(net, tok, NESTED, PARTS, rounds=2).verified
    assert not ask(net, tok, Q, ROWS, search=False).verified


def test_missing_vs_budget_and_no_implicit_rule_choice(net, tok):
    assert Options().program_prior == 0
    for prompt, lines, options in [(Q, ROWS, dict(budget=1)), (NESTED, PARTS, dict(rounds=2))]:
        r = ask(net, tok, prompt, lines, **options)
        assert r.action == "abstain" and not r.request and "budget exhausted" in r.reason
    r = ask(net, tok, Q, ROWS, neural_control=False)
    assert not r.verified and r.reason == "undecided operation" and not r.ids
    empty = ask(net, tok, Q, [])
    assert empty.action == "clarify" and "press" in empty.request
    assert ask(net, tok, Q, ROWS, neural_control=False, program_prior=1.0).verified


def test_location_conflict_and_expired_revision(net, tok):
    q = "Where is Ada?"
    pair = ["Ada is in Rome.", "Ada is located in Paris."]
    budget = max(len(tok.encode(x)) for x in pair)
    assert not ask(net, tok, q, pair, budget=budget).verified
    r = ask(net, tok, q, [*pair, *[f"other {i}|color|red" for i in range(12)]], episodic=True)
    assert r.action == "clarify" and not r.verified and "Ada" in r.request
    assert not ask(net, tok, "Where does Ada live?", pair[:1]).verified


@torch.no_grad()
def test_output_mass_prefix_and_cache(net, tok):
    data = book(tok, ROWS)
    x = torch.tensor(tok.encode(Q, add_bos=True))
    cut = len(x) - 1
    opt = Options(program_prior=1.0, separator=tok.encode("|")[0])
    r = net(x, cut, data, opt, tokenizer=tok)
    assert r.emission and not r.endpoint
    assert torch.allclose(net.probabilities(r).sum(-1), torch.ones(len(x)), atol=1e-5)
    extended = torch.cat((x, x.new_tensor([33])))
    cached = net(extended, cut, data, opt, tokenizer=tok, cache=r)
    fresh = net(extended, cut, data, opt, tokenizer=tok)
    assert torch.allclose(net.probabilities(cached), net.probabilities(fresh), atol=1e-5)
    assert torch.allclose(net.probabilities(r), net.probabilities(fresh)[:-1], atol=1e-5)
    with pytest.raises(ValueError):
        net(extended, cut, replace(data, revision=2), opt, tokenizer=tok, cache=r)
    for setting in (replace(opt, disabled=("operation",)), replace(opt, neural_control=False)):
        assert net(x, cut, data, setting, tokenizer=tok).support.sufficient


@pytest.mark.parametrize("head", HEADS)
def test_live_gradient_from_continuation(net, tok, head):
    r = read(net.train(), tok, Q, book(tok, ROWS, True))
    y = torch.full((len(r.hidden),), -100, dtype=torch.long)
    y[-1] = tok.encode("yes")[0]
    grads = torch.autograd.grad(net.loss(r, y), tuple(net.executive.heads[head].parameters()))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_replay_ceiling_and_arm_identity():
    w = Window((20,) * 513, 1, cues=(20,))
    src = {k: [w] * n for k, n in MIX.items()}
    for steps in [192, 2304]:
        arms = matched_arms(src, 7101, steps=steps, symbols=(46,))
        assert {a.positions for a in arms.values()} == {16384}
        assert len({a.targets for a in arms.values()}) == 1
        for arm in ("learned", "rows", "starts"):
            a = arms[arm]
            assert sum(k == "replay" for i in range(steps) for k, _ in a.layout(i)) <= 32 * steps // 50
        assert arms["starts"].phases[0].options.policy == "starts"


@pytest.mark.gpu
def test_cuda_controls(net, tok):
    net.cuda().train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r = read(net, tok, Q, book(tok, ROWS, True))
        y = torch.full((len(r.hidden),), -100, dtype=torch.long, device="cuda")
        y[-1] = tok.encode("yes")[0]
        loss = net.loss(r, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.executive.parameters())


def test_ordinary_lookup_decomposition():
    from dev_slm_liquid.v7.search import Book, Passage

    m = V76.scratch(Spec.tiny()).train()
    rows = ((20, 99, 31, 99, 21), (21, 99, 32, 99, 22), (26, 99, 31, 99, 23))
    data = Book(tuple(Passage(str(i), row, "test", i) for i, row in enumerate(rows)))
    r = m(torch.tensor([20, 31, 32]), 2, data, Options(separator=99))
    assert r.trace[0]["lookup_subgoal"] in ((20,), (31,), (32,))
    assert r.trace[1]["lookup_subgoal"] in ((21,), (32,))
    loss = m.loss(r, torch.tensor([-100, -100, 22]))
    grads = torch.autograd.grad(loss, tuple(m.executive.heads["decompose"].parameters()))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
