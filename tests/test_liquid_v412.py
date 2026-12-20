"""Mechanical and scientific controls for the v4.1.2 comparison."""

from copy import copy
from dataclasses import replace

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V412
from dev_slm_liquid.buttons_v41 import question
from dev_slm_liquid.curriculum import window_state
from dev_slm_liquid.mesu import MESU
from dev_slm_liquid.score_v412 import heldout, matched, predict, trace
from dev_slm_liquid.study_v412 import (
    ARMS,
    MAIN,
    SIZE,
    button_step,
    buttons,
    facts,
    fresh,
    validate_facts,
)
from dev_slm_liquid.supplied import COLORS, ITEMS, PEOPLE, loss, target


@pytest.fixture(scope="module")
def tok():
    lines = [f"The {w} has the {w}. The {w} saw the {w}. The {w} is {w}.\n" for w in (*COLORS, *PEOPLE, *ITEMS)]
    for i in range(12):
        for r in buttons(i, False):
            lines.extend(a.text() for a in r.history)
            lines.append(question(r, True) + " " + r.correct + "\n")
    return DevelopmentalTokenizer.train(lines * 5, vocab_size=1024, min_frequency=2)


def test_budget_shared_initialization_and_variants():
    base = fresh("matched", 1701)
    for name in ARMS:
        model = fresh(name, 1701)
        expected = (
            1999359 if name in ("router", "capacity", "v412", "simple412") else 1998077 if name == "fixed" else 1998334
        )
        assert model.counts()["inference_total"] == sum(p.numel() for p in model.parameters()) == expected
        weights = model.state_dict()
        for k, p in base.state_dict().items():
            if name == "fixed" and k.startswith("pointer.path_gate."):
                assert k not in weights
            else:
                assert torch.equal(p, weights[k])
    assert not any(k.startswith("binding.") for k in MESU(fresh("v412", 1701)).params)
    with pytest.raises(ValueError):
        V412(routing="answer")
    with pytest.raises(ValueError):
        V412(path_copy=False)


def test_snapshot_identity(tmp_path, monkeypatch):
    file = tmp_path / "tokenizer"
    file.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(file))
    path = tmp_path / "initial.pt"
    meta = runtime.initialize(path, file, design=V412())
    m = runtime.load_initial(path, "BACA")
    assert meta["schema"] == "unified-liquid-v4.1.2" and m.design == V412()
    assert _fingerprint(m) == meta["state_sha256"]


def test_matched_curriculum_and_visible_targets(tok):
    for i in range(8):
        a, b = buttons(i, True), buttons(i, False)
        assert [e.correct for e in a] == [e.correct for e in b]
        assert [question(e, True) for e in a] == [question(e, True) for e in b]
        assert sorted(r.text() for e in a for r in e.history) == sorted(r.text() for e in b for r in e.history)
        assert all(len({r.device for r in e.history}) == 1 for e in a)
        assert all(len({r.device for r in e.history}) == 2 for e in b)
        assert all(b[j].history == b[j + 1].history for j in range(0, SIZE, 2))
        f, g = facts(i, True), facts(i, False)
        assert [r.answer for r in f] == [r.answer for r in g]
        assert sum(len(tok.encode(s)) for r in f for s in r.records) == sum(
            len(tok.encode(s)) for r in g for s in r.records
        )
        for simple, batch in [(True, f), (False, g)]:
            validate_facts(batch)
            for row in batch:
                assert len(row.records) == 6 and row.scope.split == "train"
                assert len({x.split()[1] for x in row.records if " is " not in x}) == (4 if simple else 2)
                colors = {COLORS.index(x.split()[-1][:-1]) % 2 for x in row.records if " is " in x}
                assert colors == {0, 1}
    with pytest.raises(ValueError):
        validate_facts([replace(g[0], answer="?")])
    with pytest.raises(ValueError):
        validate_facts(heldout(2)["base"])
    with pytest.raises(ValueError):
        button_step(fresh("matched", 1701), tok, [replace(a[0], correct="gold")], False, False)


def test_mismatched_budget_and_stream_fail():
    rows = [
        dict(
            arm=k,
            stream="a" if k.startswith("simple") else "b",
            size=8,
            steps=400,
            counts=[32, 64],
            loops=4,
            tokenizer="pinned",
        )
        for k in MAIN
    ]
    matched(rows)
    for k, v in dict(stream="wrong", counts=[32, 63], loops=3, steps=500, size=4, tokenizer="altered").items():
        with pytest.raises(ValueError):
            matched([*rows, {**rows[1], k: v}])


@pytest.mark.parametrize("arm", ["matched", "product", "hybrid", "drive", "v412"])
@torch.no_grad()
def test_batched_writes_agree_with_single_session(tok, arm):
    m = fresh(arm, 1701)
    rows = buttons(3, False)
    _, actual, _, _ = button_step(m, tok, rows, True, False)
    h = torch.stack([window_state(m, tok, e) for e in rows])
    v = copy(m)
    v.frozen_h = h[:, None]
    x, y = [], []
    for e in rows:
        q = [*tok.encode(question(e, True)), *tok.reg_ids]
        word, stop = target(tok, e.correct)
        x.append(torch.tensor(q + [word]))
        y.append(torch.tensor([-100] * (len(q) - 1) + [word, stop]))
    expected, _ = v.compute_loss(
        pad_sequence(x, batch_first=True, padding_value=tok.pad_id),
        pad_sequence(y, batch_first=True, padding_value=-100),
        num_loops=4,
        checkpoint_loops=False,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_compound_outcome_independence_and_drive():
    m = fresh("v412", 1701)
    x = torch.randn(6, 256)
    key = m.cell.address(x, (0, 1), (2, 3))
    x[3:] += 100
    torch.testing.assert_close(m.cell.address(x, (0, 1), (2, 3)), key)
    assert not torch.equal(key, m.cell.address(x, (1, 2), (2, 3)))
    step = m.cell(x[0], m.cell.initial_state(), address=key)
    assert step.product.square().mean() < 1
    assert (step.rate >= m.cell.nominal / 2).all() and (step.rate <= m.cell.nominal * 2).all()


def pool():
    store = TokenIdEpisodicStore(max_episodes=3)
    a = store.add_episode("a", [40, 41, 42])
    b = store.add_episode("b", [42, 43, 44])
    c = store.add_episode("c", [45, 46, 47])
    return pack_chunk_episodes(store, [[[a, b], [c]]], chunk_size=4, k_mem=8)


def test_router_capacity_and_chunk_isolation():
    for arm in ("router", "capacity"):
        m = fresh(arm, 1701)
        mem = m.encode_episodic_memory(pool())
        q = torch.randn(1, 7, 16)
        p = torch.randn(1, 7, 32)
        start = m.cell.binding.step(mem, q, None, p)[1]
        p[:, :4] *= -1
        end = m.cell.binding.step(mem, q, None, p)[1]
        assert torch.equal(start[:, 4:], end[:, 4:])
        assert torch.equal(start[:, :4], end[:, :4]) == (arm == "capacity")
        assert not end[:, :4, 32 + 6 :].any()


def gradients(device, checkpoint):
    m = fresh("v412", 1701).to(device).train()
    x = torch.tensor([[31, 32, 33, 34, 35, 36, 37]], device=device)
    labels = torch.tensor([[40, 42, 41, 43, 45, 46, 47]], device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        value, _ = m.compute_loss(x, labels, mem_batch=pool().to(device), num_loops=4, checkpoint_loops=checkpoint)
    value.backward()
    layer = m.cell.binding
    result = [p.grad for p in (layer.request.weight, layer.record.weight, layer.strength, m.pointer.path_gate.weight)]
    assert all(g is not None and g.norm() > 0 and g.isfinite().all() for g in result)
    return result


def test_router_checkpoint_gradients():
    torch.testing.assert_close(gradients("cpu", False), gradients("cpu", True), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
def test_cuda_router_gradients():
    gradients("cuda", True)


def test_fixed_gate_and_free_decoding(tok):
    for arm in ("fixed", "v412"):
        m = fresh(arm, 1701).train()
        value, *_ = loss(m, tok, facts(0, False))
        value.backward()
        assert value.isfinite() and m.cell.binding.roles.weight.grad.norm() > 0
        m.eval()
        with torch.inference_mode():
            rows = heldout(3)["has"]
            before = _fingerprint(m)
            a = predict(m, tok, rows, reference=True)
            b = predict(m, tok, [replace(e, answer="?") for e in rows])
            assert torch.equal(a, b) and before == _fingerprint(m)


def test_competing_trace_is_frozen_and_preserves_original_decode(tok):
    m = fresh("v412", 1701).eval()
    before = _fingerprint(m)
    rows = heldout(3)
    result = trace(m, tok, 3)
    hits = {}
    with torch.inference_mode():
        for key in result["metrics"]:
            words = predict(m, tok, rows[key])
            hits[key] = words == torch.tensor([target(tok, r.answer)[0] for r in rows[key]])
            for label, choices in (("items", ITEMS), ("colors", COLORS)):
                valid = torch.tensor([target(tok, w)[0] for w in choices])
                assert result["metrics"][key]["learned_" + label] == int(torch.isin(words, valid).sum())
    for key, counts in result["pairs"].items():
        assert counts["learned"] == int((hits["competition"] & hits[key]).sum())
        assert all(0 <= n <= 3 for n in counts.values())
    assert _fingerprint(m) == before
