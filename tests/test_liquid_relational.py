"""Mechanical contracts for the v3 matrix, token routers and scoped controller."""

from copy import copy
from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import MemoryManager, Scope
from dev_slm.memory.library import Record as Page
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.contexts import CODES, Bank, Event, Evidence
from dev_slm_liquid.curriculum import trial, window_state
from dev_slm_liquid.liquid import Liquid
from dev_slm_liquid.mesu import MESU
from dev_slm_liquid.model import scratch
from dev_slm_liquid.relational import V3, RelationalLiquid, address_penalty, rank_adjustment, routed_bias, routed_read
from dev_slm_liquid.scan import Row
from dev_slm_liquid.session import Record, Session
from dev_slm_liquid.spectral import audit
from dev_slm_liquid.stream import ObservationText, Reading

SCOPE = Scope("fixture", "train")
IDS = torch.tensor([[31, 55, 63, 42, 38, 56, 30, 42, 67, 81, 53]])
ROWS = (Row(SCOPE, (Event("a", 0, 4, 1), Event("b", 5, 8, 6))),)


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train([trial(1, i).prompt() for i in range(40)] * 3, vocab_size=512, min_frequency=2)


@pytest.mark.parametrize("variant,total", [("A", 1985416), ("B", 1996936), ("C", 1989768), ("D", 1993864)])
def test_capacity_and_zero_entry(variant, total):
    base = scratch()
    model = scratch(design=V3(variant=variant))
    assert sum(p.numel() for p in model.inference_parameters()) == total == model.counts()["inference_total"]
    assert hasattr(model.cell, "O") == (variant == "B")
    assert hasattr(model.cell, "O_mem") == (variant == "D")
    assert runtime.manifest(base)["schema"] == "unified-liquid-v2"
    params = [id(p) for g in model.parameter_groups_for_optim() for p in g]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    with torch.no_grad():
        actual = model.forward_logits(IDS, rows=ROWS, num_loops=4)[0]
        expected = base.forward_logits(IDS, num_loops=4)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    loss, _ = model.compute_loss(IDS, IDS.roll(-1, 1), rows=ROWS, num_loops=2)
    loss.backward()
    router = model.cell.O if variant == "B" else model.cell.O_rel
    assert router.weight.grad.norm() > 0 and model.cell.P.weight.grad.norm() == 0
    if variant == "D":
        assert model.cell.O_mem.weight.grad is None


def test_matrix_write_locality_and_spectral_reconstruction():
    cell = RelationalLiquid(V3())
    x = torch.randn(256)
    matrix = torch.randn(32, 16)
    k = torch.eye(16)[0]
    step = cell(x, matrix, address=k, code=CODES[2])
    expected = Liquid.forward(cell, x, matrix @ k, code=CODES[2])
    torch.testing.assert_close(step.h @ k, expected.h)
    assert torch.equal(step.h[:, 1:], matrix[:, 1:])
    assert torch.equal(cell(x, matrix, address=k, dt=0).h, matrix)
    q = torch.nn.functional.normalize(torch.randn(16), dim=0)
    torch.testing.assert_close((step.h - matrix) @ q, (expected.h - matrix @ k) * (k @ q))
    info, _ = audit(cell, step, CODES[2], "candidate", 0)
    assert info["relative_error"] < 1e-4
    assert address_penalty(torch.eye(16)) == 0 and address_penalty(torch.stack([k, k])) == 1
    with pytest.raises(ValueError):
        cell(x, matrix)


@torch.no_grad()
def test_subject_address_precedes_payload(tok):
    model = scratch(design=V3())
    cell = model.cell
    keys = []
    for obj, color, lit in [("lamp", "red", True), ("lamp", "blue", False), ("valve", "red", True)]:
        r = Reading("Striped", obj, color, lit)
        ids, e = r.encode(tok, "event")
        assert e == ObservationText(r.text()).encode(tok, "event")[1]
        ids = torch.tensor(ids)
        raw = model.forward_prelude_hidden(ids[None])[0]
        keys.append(cell.address(raw[ids >= 16], e.subject))
    torch.testing.assert_close(keys[0], keys[1], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(keys[0], keys[2])
    torch.testing.assert_close(torch.stack(keys).norm(dim=1), torch.ones(3))
    torch.testing.assert_close(cell.query_adapter.weight, torch.eye(16))


@torch.no_grad()
def test_matrix_batch_and_session_agree_on_renewal(tok):
    m = scratch(design=V3())
    example = trial(2, 4, "development")
    s = Session(m, tok, example.scope, fork_b=False)
    for i, r in enumerate(example.history):
        s.observe(Record(s.scope, str(i), "log", 1, r))
    from dev_slm_liquid.scan import cue_key

    key = cue_key(m, [i for i in tok.encode(example.panel) if i >= 16])
    _, chosen = s.bank.read(key, soft=True)
    assert len(s.bank.slots) == 2 and chosen.shape == (32, 16)
    torch.testing.assert_close(chosen, window_state(m, tok, example), rtol=1e-5, atol=1e-5)
    with MemoryManager(tok) as manager:
        assert s.answer(s.scope, manager, example.prompt(), max_ids=2)["searches"] == 0
        manager.publish(s.scope, [Page("book", "a", "episodic", "lamp red", "log")])
        assert s.answer(s.scope, manager, example.prompt(), max_ids=2)["searches"] == 0
        assert len(s.bank.slots) == 2
    s.revoke(s.scope, "log")
    assert not s.bank.slots


@torch.no_grad()
def test_probe_rollback_split_and_restore():
    bank = Bank(SCOPE)
    cell = RelationalLiquid(V3())

    def emit(panel, lit):
        e = Event(str(bank.cursor), 0, 2, 1, "lamp", "red", "light", lit)
        return bank.observe(cell, Evidence(e, torch.randn(256), (panel,), CODES[panel], torch.eye(16)[1]))

    for _ in range(16):
        emit(0, True)
    a = bank.active
    old = bank.current
    speculative = emit(1, False)
    assert bank.current is old and bank.probe and speculative.shape == (32, 16)
    emit(1, False)
    emit(1, False)
    assert bank.active != a and bank.slots[a] is old
    assert bank.current.trace.a.shape == (32,)
    selected, hard = bank.read(CODES[0])
    assert selected == a and torch.equal(hard, old.h)
    assert bank.read(CODES[0], soft=True)[1].shape == (32, 16)
    emit(0, True)
    assert bank.active == a


@torch.no_grad()
def test_nonzero_router_cache_future_isolation_and_sensor_values():
    m = scratch(design=V3())
    m.cell.O_rel.weight.normal_(std=0.2)

    def forward(ids, rows=ROWS, **kwargs):
        return m.forward_hidden(ids, num_loops=4, rows=rows, use_cache=True, **kwargs)[:2]

    full, cache = forward(IDS)
    no_state, base = forward(IDS, ())
    assert not torch.allclose(full, no_state)
    torch.testing.assert_close(full[:, :3], no_state[:, :3])
    # At entry the sensory values and all keys remain untouched.
    k, v = cache.core_kvs[0]
    k0, v0 = base.core_kvs[0]
    torch.testing.assert_close(k, k0)
    torch.testing.assert_close(v[:, :1], v0[:, :1])
    assert not torch.equal(v[:, 1:], v0[:, 1:])
    for cut in (1, 3, 4, 6, 9):
        prefix, past = forward(IDS[:, :cut])
        suffix, end = forward(IDS[:, cut:], (), past_cache=past)
        torch.testing.assert_close(full, torch.cat((prefix, suffix), 1), atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(end.cursors[0].h, cache.cursors[0].h, atol=2e-5, rtol=2e-5)
    assert cache.expand_batch(2).cursors[1].bank.cursor == 2
    assert m.core.role_bias is None and m.frozen_h is None


def memory_batch():
    store = TokenIdEpisodicStore(max_episodes=4, key_dim=128)
    record = store.add_episode("one", [40, 41, 42, 43])
    return pack_chunk_episodes(store, [[[record]]], k_mem=4)


def test_checkpoint_gradients_and_joint_wires():
    m = scratch(design=V3(learned_pool=True)).train()
    assert m.counts()["inference_total"] == 1994120
    with torch.no_grad():
        m.cell.O_rel.weight.normal_(std=0.1)
        m.cell.O_mem.weight.normal_(std=0.1)

    def grad(checkpoint):
        m.zero_grad()
        loss, _ = m.compute_loss(
            IDS, IDS.roll(-1, 1), rows=ROWS, mem_batch=memory_batch(), checkpoint_loops=checkpoint, num_loops=4
        )
        loss.backward()
        return {k: p.grad.clone() for k, p in m.cell.named_parameters()}

    first = grad(False)
    for name in ("W_k.weight", "query_adapter.weight", "key_pool", "O_rel.weight", "O_mem.weight"):
        assert first[name].norm() > 0 and first[name].isfinite().all()
    torch.testing.assert_close(grad(True), first, atol=1e-5, rtol=1e-4)


def test_checkpoint_schema_and_mesu_partition(tmp_path, tok, monkeypatch):
    path = tmp_path / "v3.pt"
    tokenizer = tmp_path / "tok"
    tokenizer.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tokenizer))
    meta = runtime.initialize(path, tokenizer, design=V3())
    assert meta["schema"] == "unified-liquid-v3"
    model = runtime.load_initial(path, "BACA")
    assert model.design == V3()
    joint = runtime.Joint(model)
    joint.save(tmp_path / "joint.pt")
    resumed = runtime.Joint.restore(tmp_path / "joint.pt", arm="BACA", stream="")
    assert _fingerprint(resumed.model) == _fingerprint(model)
    posterior = MESU(model.eval())
    assert set(posterior.params).isdisjoint({"W_k.weight", "query_adapter.weight", "O_mem.weight"})
    assert "O_rel.weight" in posterior.params
    with pytest.raises(ValueError):
        MESU(scratch()).load_state_dict(posterior.state_dict())
    with pytest.raises(ValueError):
        scratch("BLC", design=V3())
    with pytest.raises(ValueError):
        V3(sensory_only=True)


@pytest.mark.gpu
def test_cuda_v3_joint_backward():
    m = scratch(design=V3()).cuda().train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = m.compute_loss(
            IDS.cuda(),
            IDS.roll(-1, 1).cuda(),
            rows=ROWS,
            mem_batch=memory_batch().to("cuda"),
            num_loops=4,
            checkpoint_loops=True,
        )
    loss.backward()
    for router in (m.cell.O_rel, m.cell.O_mem):
        assert router.weight.grad.isfinite().all() and router.weight.grad.norm() > 0


@torch.no_grad()
def test_dense_routing_precedes_budget_without_expanding_access(tok):
    scope = Scope("lab")
    m = scratch(design=V3())
    prompt = "Striped panel. At the lamp, I press"
    ids = torch.tensor([tok.encode(prompt)])
    first = Page("book", "a", "episodic", "lamp red", "log")
    second = replace(first, key="b", text="lamp blue")
    hidden = replace(first, key="c", text="lamp green", access="private")
    with MemoryManager(tok) as manager:
        manager.publish(scope, [first, second, hidden])
        budget = max(len(tok.encode(p.text)) for p in (first, second))
        hits = manager.read(scope, prompt, calls=1, budget=budget).hits
        assert len(hits) == 1

        def prioritize(candidates):
            assert {c.record.uid for c in candidates} == {first.uid, second.uid}
            return [-1 if c.record.uid == hits[0].record.uid else 1 for c in candidates]

        shifted = routed_read(manager, scope, prompt, prioritize, calls=1, budget=budget)
        assert shifted.tokens <= budget and len(shifted.hits) == 1 and shifted.hits[0].row != hits[0].row
        assert manager.pack(shifted) is not None
        assert manager.read(scope, prompt, calls=1, budget=budget).hits == hits

        base = m.encode_query_vector(ids)
        m.frozen_h = torch.randn(32, 16)
        assert rank_adjustment(m, tok, prompt) is None
        m.cell.O_mem.weight.normal_(std=2)
        steered = m.encode_query_vector(ids)
        assert not torch.allclose(base, steered)
        torch.testing.assert_close(steered.norm(dim=1), torch.ones(1))
        adjust = rank_adjustment(m, tok, prompt)
        assert any(abs(v) > 1e-7 for v in adjust(tuple(hits)))
        assert hidden.uid not in routed_read(manager, scope, prompt, adjust).visible
        joint = scratch(design=V3())
        joint.cell.O_mem.weight.normal_(std=1)
        s = Session(joint, tok, Scope("lab", session="demo"))
        assert s.fork_b
        s.observe(Record(s.scope, "r", "log", 1, Reading("Striped", "lamp", "red", True)))
        reply = s.answer(s.scope, manager, prompt, max_ids=2, options=("red", "blue"))
        assert 0 < reply["searches"] <= 4 and len(reply["scores"]) == 2


@torch.no_grad()
def test_matrix_per_token_queries_and_no_input_mutation():
    m = scratch(design=V3())
    m.cell.W_k.weight.copy_(torch.eye(16, 256))
    x = torch.eye(256)[:2][None]
    state = torch.randn(32, 16)
    read = m.cell.recall(state, x)
    torch.testing.assert_close(read[0], state[:, :2].T)
    reference = copy(m)
    reference.frozen_h = state
    m.cell.O_rel.weight.normal_(std=0.1)
    shifted = reference.forward_hidden(IDS, num_loops=2)[0]
    assert m.frozen_h is None and m.core.role_bias is None
    assert not torch.equal(shifted, m.forward_hidden(IDS, num_loops=2)[0])


@pytest.mark.parametrize("chunks", [1, 3])
@torch.no_grad()
def test_unsteered_memory_bias_is_exactly_the_frozen_reference(chunks):
    model = scratch(design=V3())
    store = TokenIdEpisodicStore(max_episodes=4, key_dim=128)
    record = store.add_episode("one", [40, 41, 42, 43])
    data = pack_chunk_episodes(store, [[[record]] * chunks], k_mem=8, chunk_size=4)
    mem = model.encode_episodic_memory(data)
    x = torch.randn(1, 11, 256)
    for keys in (mem, replace(mem, k_tok_live=None)):
        zero = torch.zeros(1, 11, 128)
        original = model._compute_mem_bias(x, keys)
        torch.testing.assert_close(routed_bias(model, x, keys, zero), original, atol=0, rtol=0)
        guided = routed_bias(model, x, keys, torch.randn_like(zero))
        assert not torch.equal(original, guided)
        assert torch.equal(original.isfinite(), guided.isfinite())
        assert torch.equal(original[..., -1], guided[..., -1])
