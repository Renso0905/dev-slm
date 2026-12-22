"""v7.7 behavior and differentiation contracts. No optimizer steps."""

from dataclasses import replace

import pytest
import torch

from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.v76.export import restore as prior
from dev_slm_liquid.v76.spec import HEADS
from dev_slm_liquid.v77.controls import ARMS, policy
from dev_slm_liquid.v77.curriculum import MIX, Window, controlled_streams, matched_arms, readiness
from dev_slm_liquid.v77.decoder import accepts
from dev_slm_liquid.v77.diagnostics import ask, book, intervene, interventions, read
from dev_slm_liquid.v77.export import restore, save_initial
from dev_slm_liquid.v77.model import V77
from dev_slm_liquid.v77.spec import Options, Spec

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
    return V77.scratch(replace(Spec.tiny(), vocab=tok.vocab_size)).eval()


def test_export_and_ledger(tmp_path):
    with torch.device("meta"):
        assert sum(p.numel() for p in V77().parameters()) == Spec().count() == 100_000_000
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
        ("decompose", "tree"),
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

    m = V77.scratch(Spec.tiny()).train()
    rows = ((20, 99, 31, 99, 21), (21, 99, 32, 99, 22), (26, 99, 31, 99, 23))
    data = Book(tuple(Passage(str(i), row, "test", i) for i, row in enumerate(rows)))
    r = m(torch.tensor([20, 31, 32]), 2, data, Options(separator=99))
    assert r.trace[0]["lookup_subgoal"] in ((20,), (31,), (32,))
    assert r.trace[1]["lookup_subgoal"] in ((21,), (32,))
    loss = m.loss(r, torch.tensor([-100, -100, 22]))
    grads = torch.autograd.grad(loss, tuple(m.executive.heads["decompose"].parameters()))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_derived_credit_reaches_each_premise_and_rejected_votes(net, tok):
    data = book(tok, ROWS + ["spare|limit|5"])
    target = torch.tensor(tok.encode("yes"))

    # Preserve gradients while deliberately reversing both operation votes.
    def wrong(layer, args, out):
        label = net.tokens(torch.tensor(tok.encode("below"))).mean(0)
        return out - out.detach() + 4 * torch.nn.functional.normalize(label, dim=0)

    handles = [net.executive.heads[k].register_forward_hook(wrong) for k in ("operation", "hypothesis")]
    try:
        r = read(net.train(), tok, Q, data)
    finally:
        for handle in handles:
            handle.remove()
    assert not r.support.sufficient and r.emission is None and r.credit is not None
    a, b = r.credit.terms(target)
    assert a > 0 and b > 0 and r.credit.sources and set(r.credit.sources) == {"0", "1"}
    names, scores = r.credit.evidence[0]
    g, op, hyp = torch.autograd.grad(a + b, (scores, r.credit.operation, r.credit.hypothesis), retain_graph=True)
    assert g[names.index("2")] > 0 and all(g[names.index(k)] < 0 for k in ("0", "1"))
    assert op[0] < 0 < op[1] and hyp[0] < 0 < hyp[1]
    for head in ("query", "operation", "hypothesis"):
        grads = torch.autograd.grad(a + b, tuple(net.executive.heads[head].parameters()), retain_graph=True)
        assert all(x.isfinite().all() and x.abs().sum() > 0 for x in grads)
    unrelated = torch.tensor(tok.encode("unrelated"))
    assert all(x == 0 for x in r.credit.terms(unrelated))
    y = torch.full((len(r.hidden),), -100, dtype=torch.long)
    y[-1] = target[0]
    before = net.loss(r, y)
    legacy = replace(r, options=policy("old_loss", r.options))
    expected = sum(r.credit.terms(y[-1:])) * 0.1
    assert torch.allclose(before - net.loss(legacy, y), expected, atol=2e-6)
    assert net.stamp() == r.stamp


def test_no_credit_for_incomplete_or_conflicting_evidence(net, tok):
    for lines in (ROWS[:1], ROWS + ["press|limit|90"]):
        assert read(net.train(), tok, Q, book(tok, lines)).credit is None


def test_boolean_identical_operations_still_teach_synthesis(net, tok):
    r = read(net.train(), tok, "are press ready or door open true?", book(tok, ["press|ready|true", "door|open|true"]))
    a, b = r.credit.terms(torch.tensor(tok.encode("yes")))
    assert a > 0 and b > 0
    (gradient,) = torch.autograd.grad(b, r.credit.binary[1])
    assert gradient[0] < 0 < gradient[1]


@torch.no_grad()
def test_full_vocabulary_query_and_fixed_control(net, tok):
    data = book(tok, ROWS)
    with intervene(net, tok, "query", "blue"):
        r = read(net, tok, Q, data)
    assert set(r.trace[0]["generated_terms"]).isdisjoint(tok.encode(Q))
    assert len(r.trace[0]["generated_terms"]) == 3
    assert set(r.trace[0]["generated_terms"]) <= set(r.trace[0]["terms"])
    baseline = read(net, tok, Q, data, expanded_query=False)
    assert all(not x["generated_terms"] for x in baseline.trace)
    assert not torch.allclose(r.trace[0]["query"], baseline.trace[0]["query"])
    fixed = read(net, tok, Q, data, fixed_query=True)
    assert all(not z["challenge"] for z in fixed.trace)
    assert torch.equal(fixed.trace[0]["query"], fixed.trace[-1]["query"])


def test_resolve_dependencies_in_order(net, tok):
    q = "does machine a satisfy the cooling rule?"
    lines = ["machine a|temperature|85", "machine a|cooling|unavailable"]
    for rows in ([], lines):
        r = ask(net, tok, q, rows)
        assert r.request == "Which part does machine a use?" and not r.ids
    rows = lines + ["machine a|uses|cartridge b"]
    missing = ask(net, tok, q, rows)
    assert missing.request == "Above what temperature does cartridge b require cooling?"
    assert "cartridge b" not in ask(net, tok, q, lines).request
    assert ask(net, tok, q, rows + ["cartridge b|requires cooling above|70"], program_prior=1).verified


def test_counterevidence_is_actually_read(net, tok):
    rows = ROWS + ["press|limit|90"]
    result = read(net, tok, Q, book(tok, rows), program_prior=1)
    assert not result.support.sufficient
    assert any(s["contradiction"] and s["checked"] for s in result.trace)
    assert all(set(s["checked"]) <= set(s["packed"]) for s in result.trace)
    old = read(net, tok, Q, book(tok, rows), challenge=False)
    assert not old.support.sufficient and not any(s["challenge"] for s in old.trace)


@pytest.mark.parametrize(
    "prompt,answer",
    [
        ("sum of north count and south count and depot limit", "40"),
        ("product of north count and south count and depot limit", "2052"),
        ("is the product of north count and south count above depot limit?", "yes"),
        ("is north count higher than depot limit?", "no"),
        ("does depot limit exceed north count?", "yes"),
    ],
)
def test_multistep_plan(net, tok, prompt, answer):
    r = ask(net, tok, prompt, PARTS, program_prior=1.0, steps=12)
    assert r.verified and tok.decode(r.ids) == answer
    if prompt.startswith(("sum", "product")):
        assert len(r.trace[-1]["program"]["tree"]) == 2


@torch.no_grad()
def test_open_vocabulary_explanation_and_evidence_verification(net, tok):
    q = "sum of north count and south count"
    data = book(tok, PARTS)
    r = read(net, tok, q, data, program_prior=1.0, explain=True)
    assert r.proof
    positions = torch.tensor([r.boundary])
    word, token, span = net.decoder.routes(net, r, r.hidden[-1:], positions)
    assert torch.allclose(word.sum(), torch.tensor(1.0), atol=1e-5) and not token.any() and not span.any()
    assert int((word > 0).sum()) > len(r.emission[0])
    assert accepts(r, tok, tok.encode("9 + 12 = 21"))
    assert accepts(r, tok, tok.encode("the sum is 21"))
    for wrong in ("8 + 13 = 21", "12 + 9 = 22", "the product is 21", "21 and 99", "12 + 9 = 21 plus extra"):
        assert not accepts(r, tok, tok.encode(wrong))
    assert not ask(net, tok, q, PARTS[:1], program_prior=1.0, explain=True).ids


def test_control_ledgers_and_grounded_readiness(net, tok):
    w = Window.from_text(tok, NESTED, "yes")
    assert w.min_rounds == 4
    basic = Window((20, 21, 22, 23, 24), 1, cues=(20,), min_rounds=4)
    streams = controlled_streams({k: [basic] * n for k, n in MIX.items()}, 7101, steps=24, symbols=(46,), positions=32)
    assert set(streams) == set(ARMS)
    for a in streams.values():
        assert (a.positions, a.targets) == (32, 24)
        assert a.layout(0) == streams["full"].layout(0)
        phase, _ = a.batch(0, "cpu")
        assert phase.options.rounds >= 4
    assert len({a.identity for a in streams.values()}) == len(streams)
    assert not policy("no_core").recurrent and not policy("no_liquid").local and not policy("no_symbolic").composition
    ready = readiness(net, [replace(w, book=book(tok, PARTS))], tok, Options(program_prior=1.0))
    assert ready["grounded_exact"] == 1 and ready["withheld"] == 0


def test_real_core_bypass_and_text_planning(net, tok):
    calls = []
    hs = [
        net.core[0].register_forward_hook(lambda *_: calls.append("block")),
        net.executive.register_forward_hook(lambda *_: calls.append("exec")),
    ]
    try:
        read(net, tok, "some text", book(tok, []))
        assert calls.count("block") == calls.count("exec") == 4
        calls.clear()
        read(net, tok, Q, book(tok, ROWS), recurrent=False)
        assert calls == ["exec"] * 4
        calls.clear()
        read(net, tok, Q, book(tok, ROWS), neural_control=False)
        assert calls == ["block"] * 4
    finally:
        for h in hs:
            h.remove()


def test_explanation_session_release(net, tok, monkeypatch):
    # Force the proposed sequence to test the release boundary, never the accuracy.
    for text, ok in (("the sum is 21", True), ("9 + 12 = 21", True), ("13 + 8 = 21", False)):
        ids = tok.encode(text)

        def emit(model, r, n, ids=ids):
            return (ids[len(r.hidden) - 1 - r.boundary],), ()

        monkeypatch.setattr(net.decoder, "choose", emit)
        result = ask(
            net, tok, "sum of north count and south count", PARTS, steps=len(ids), program_prior=1, explain=True
        )
        assert result.verified == ok
        assert result.ids == (ids if ok else [])
        assert all(len(cited) == 2 for cited in result.sources)


def test_matched_start_and_restart_without_update(net, tok, tmp_path):
    from dev_slm_liquid.v76.model import V76
    from dev_slm_liquid.v77.train import Trainer

    previous = V76.scratch(net.spec)
    assert all(torch.equal(t, previous.state_dict()[k]) for k, t in net.state_dict().items())
    trainer = Trainer(net, tokenizer=tok, protect_reader=True)
    assert all(p.requires_grad for p in net.executive.parameters())
    destination = tmp_path / "runtime.pt"
    trainer.save(destination, 3, 17)
    replay, cursor = Trainer.load(destination, 3, tokenizer=tok)
    assert replay.step == trainer.step == 0 and cursor == 17
    assert all(torch.equal(t, replay.model.state_dict()[k]) for k, t in net.state_dict().items())
    assert all(p.requires_grad for p in replay.model.executive.parameters())
    assert not any(p.requires_grad for p in replay.model.tokens.parameters())


def test_frozen_plan_and_query_controls(net, tok):
    a = read(net, tok, NESTED, book(tok, PARTS), neural_plans=False, program_prior=1)
    assert len(a.credit.sequences) == 3
    b = read(net, tok, NESTED, book(tok, PARTS), program_prior=1)
    assert len(b.credit.sequences) == 9
    assert a.support.sufficient and b.support.sufficient
    assert not any(x["generated_terms"] for x in read(net, tok, Q, book(tok, ROWS), disabled=("query",)).trace)
    assert not any(x["challenge"] for x in read(net, tok, Q, book(tok, ROWS), disabled=("hypothesis",)).trace)
