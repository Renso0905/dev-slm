"""Opt-in BACA 4.1, causal addresses, gradient path and matched experiment controls."""

from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V41
from dev_slm_liquid.buttons_v41 import button_loss, opening, question, twins
from dev_slm_liquid.compare_v41 import fresh
from dev_slm_liquid.curriculum import window_state
from dev_slm_liquid.mesu import MESU
from dev_slm_liquid.path_probe_v41 import without_path
from dev_slm_liquid.probe_buttons_v41 import buttons
from dev_slm_liquid.score_v41 import paired
from dev_slm_liquid.session import Session
from dev_slm_liquid.stream import ObservationText
from dev_slm_liquid.supplied import COLORS, ITEMS, PEOPLE
from dev_slm_liquid.supplied_eval import cases, generate


@pytest.fixture(scope="module")
def tok():
    lines = [f"The {w} has the {w}. The color for the {w} is {w}.\n" for w in (*COLORS, *ITEMS, *PEOPLE)]
    lines.extend(r.text() for i in range(8) for e in twins(i, "train") for r in e.history)
    return DevelopmentalTokenizer.train(lines * 16, vocab_size=1024, min_frequency=2)


def pool(chunks=False):
    store = TokenIdEpisodicStore(max_episodes=3)
    a = store.add_episode("a", [40, 41, 42])
    b = store.add_episode("b", [42, 43, 44])
    c = store.add_episode("c", [45, 46, 47])
    return pack_chunk_episodes(store, [[[a, b], [c]] if chunks else [[a, b]]], chunk_size=4, k_mem=8)


def test_frozen_probe_contracts(tok):
    m = fresh("v41", 1701)
    before = _fingerprint(m)
    report = buttons(m, tok, 2)
    assert report["off"]["both"] == report["off"]["flips"] == 0
    assert report["split"] == report["saved_a"] == 4
    assert report["immediate"]["flips"] == report["swapped"]["flips"]
    assert 0 <= report["both_relations"] <= 4
    assert without_path(m, tok, 2)["fingerprint"] == before == _fingerprint(m)
    assert paired(([1, 2], [True, False]), ([2, 1], [True, True]))["both"] == 1


def test_budget_identity_and_restore(tmp_path, monkeypatch):
    m = fresh("v41", 1701)
    assert m.counts()["inference_total"] == sum(p.numel() for p in m.parameters()) == 1998334
    grouped = [id(p) for group in m.parameter_groups_for_optim() for p in group]
    assert len(grouped) == len(set(grouped)) == len(list(m.parameters()))
    shared = fresh("v4", 1701).state_dict()
    assert all(torch.equal(m.state_dict()[k], v) for k, v in shared.items())
    assert not any("path_gate" in k for k in MESU(m).params)
    tokenfile = tmp_path / "fixture"
    tokenfile.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tokenfile))
    path = tmp_path / "initial.pt"
    info = runtime.initialize(path, tokenfile, design=V41())
    assert info["schema"] == "unified-liquid-v4.1"
    assert runtime.load_initial(path, "BACA").design == V41()
    with pytest.raises(ValueError):
        V41(addressing="answer")


@torch.no_grad()
def test_address_is_causal_and_shared_with_session(tok):
    row, other = twins(0, "train")
    a, b = row.history
    for arm in ("v4", "v41", "action"):
        m = fresh(arm, 1701)

        def key(r):
            ids, e = r.encode(tok, "e")
            assert ObservationText(r.text()).encode(tok, "e")[1].action_span == e.action_span
            ids = torch.tensor(ids)
            features = m.forward_prelude_hidden(ids[None])[0, ids >= 16]
            return m.cell.address(features, e.subject, e.action_span)

        assert torch.equal(key(a), key(replace(a, lit=not a.lit)))
        assert torch.equal(key(a), key(b)) == (arm == "v4")
        h, _, _ = opening(m, tok, [row, other])
        for i, e in enumerate((row, other)):
            torch.testing.assert_close(h[i], window_state(m, tok, e), rtol=2e-4, atol=2e-5)
        assert question(row, True) == question(other, True)
        with pytest.raises(ValueError):
            button_loss(m, tok, list(twins(0, "development")), False, 0)
        with pytest.raises(ValueError):
            button_loss(m, tok, [replace(row, correct=other.correct)], True, 0)


def test_path_changes_only_single_copy():
    m = fresh("v41", 1701)
    src = m.encode_episodic_memory(pool()).sources
    h = torch.randn(1, 1, 256)
    state = torch.zeros(1, 1, 72)
    state[..., 65] = 1
    a = m.pointer.scores(m.pointer.read_features(h, state), src)
    b = m.pointer.scores(m.pointer.read_features(h, state.roll(1, -1)), src)
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])
    assert a[1][0, 0, 1] > b[1][0, 0, 1] and b[1][0, 0, 2] > a[1][0, 0, 2]
    assert not a[1].exp()[..., 6:].any()
    empty = replace(src, valid=torch.zeros_like(src.valid), pairs=torch.zeros_like(src.pairs))
    scores = m.pointer.scores(m.pointer.read_features(h, state), empty)
    assert scores[0][..., 0] == 0 and scores[1].isneginf().all()
    with pytest.raises(ValueError):
        m.pointer.scores(h, src)


def gradients(device, checkpoint):
    m = fresh("v41", 1701).to(device).train()
    x = torch.tensor([[35, 50, 37, 36, 72, 76, 81]], device=device)
    labels = torch.tensor([[40, 42, 41, 43, 45, 46, 47]], device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        loss, _ = m.compute_loss(
            x, labels, mem_batch=pool(True).to(device), num_loops=4, checkpoint_loops=checkpoint, chunk_tokens=2
        )
    loss.backward()
    grads = [p.grad for p in (m.pointer.path_gate.weight, m.cell.binding.roles.weight, m.cell.binding.controls.weight)]
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    return grads


def test_replayed_path_gradients():
    torch.testing.assert_close(gradients("cpu", True), gradients("cpu", False), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
def test_cuda_path():
    gradients("cuda", True)


@torch.no_grad()
def test_cache_slicing_and_scope(tok):
    m = fresh("v41", 1701)
    mem = m.encode_episodic_memory(pool())
    x = torch.tensor([[40, 52, 37, 36, 72, 76, 81]])
    opts = dict(encoded_mem=mem, num_loops=4, pointer_features=True, use_cache=True)
    full = m.forward_hidden(x, **opts)[0]
    prefix, cache, _ = m.forward_hidden(x[:, :4], **opts)
    tail = m.forward_hidden(x[:, 4:], past_cache=cache, **opts)[0]
    assert full.size(-1) == 264 and m.forward_hidden(x, encoded_mem=mem)[0].size(-1) == 256
    torch.testing.assert_close(full, torch.cat((prefix, tail), 1), rtol=3e-5, atol=3e-5)
    before = _fingerprint(m)
    rows = cases("base", 2)
    assert generate(m, tok, rows) == generate(m, tok, [replace(e, answer="?") for e in rows])
    scope = Scope("scope", session="t")
    session = Session(m, tok, scope)
    with MemoryManager(tok) as manager:
        manager.publish(scope, [Record("book", str(i), "episodic", s, "page") for i, s in enumerate(rows[0].records)])
        reply = session.answer(scope, manager, rows[0].prompt, max_ids=2, options=("blue", "gold"))
        assert len(reply["scores"]) == 2 and reply["searches"] > 0
    assert not session.bank.slots and before == _fingerprint(m)
