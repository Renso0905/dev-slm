"""Contracts for the 2M v4 reader and the isolated three-way comparison."""

from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V4, BoundMemory
from dev_slm_liquid.compare_v4 import BUDGET, check_budget, fresh, restore, visible_batch
from dev_slm_liquid.contexts import Event
from dev_slm_liquid.mesu import MESU
from dev_slm_liquid.model import scratch
from dev_slm_liquid.probe_v4 import probe
from dev_slm_liquid.scan import Row
from dev_slm_liquid.supplied import COLORS, ITEMS, LOOPS, PEOPLE, TOKENIZER

IDS = torch.tensor([[31, 52, 38, 50, 71, 36, 80]])
ROWS = (Row(Scope("abc", "train"), (Event("e", 0, 3),)),)


def pool(*, bridge=42, swapped=False, chunks=False):
    store = TokenIdEpisodicStore(max_episodes=4)
    a = store.add_episode("a", [40, 41, bridge])
    b = store.add_episode("b", [bridge, 43, 44])
    c = store.add_episode("c", [46, 47, 48])
    records = [b, a, c] if swapped else [a, b, c]
    return pack_chunk_episodes(store, [[records, [c]] if chunks else [records]], chunk_size=4, k_mem=12)


def test_budget_and_controls():
    m = fresh("V4", 1701)
    assert sum(p.numel() for p in m.parameters()) == m.counts()["inference_total"] == 1998077
    assert m.counts()["train_total"] == 1998077
    assert sum(p.numel() for p in scratch(design=V4(learned_pool=True, channel_gate=True)).parameters()) < 2000000
    grouped = [id(p) for group in m.parameter_groups_for_optim() for p in group]
    assert len(grouped) == len(set(grouped)) == len(list(m.parameters()))
    v3 = fresh("D", 1701)
    shared = dict(v3.named_parameters())
    assert all(torch.equal(shared[k], p) for k, p in m.named_parameters() if not k.startswith("cell.binding."))
    with torch.no_grad():
        torch.testing.assert_close(m.forward_logits(IDS, rows=ROWS)[0], v3.forward_logits(IDS, rows=ROWS)[0])
    with pytest.raises(ValueError, match="without MTP"):
        m.compute_loss(IDS, IDS, IDS)
    with pytest.raises(ValueError):
        V4(variant="A")
    with pytest.raises(ValueError):
        V4(bridge=1)


@torch.no_grad()
def test_evidence_identity_scope_and_order():
    m = scratch(design=V4())
    original = m.encode_episodic_memory(pool())
    assert isinstance(original, BoundMemory)
    ev = original.evidence
    assert torch.linalg.matrix_rank(ev.matrix).item() == 3
    assert ev.links[0, 2, 3] == ev.links[0, 3, 2] == 1
    assert ev.links.sum() == 2 and not ev.forward[0, :3, 3:].any()
    assert not ev.reverse[0, 9:].any() and not ev.forward[0, :, 9:].any()
    renamed = m.encode_episodic_memory(pool(bridge=77)).evidence
    assert torch.equal(renamed.links, ev.links)
    assert not torch.equal(renamed.matrix, ev.matrix)
    permuted = m.encode_episodic_memory(pool(swapped=True))
    torch.testing.assert_close(permuted.evidence.matrix, ev.matrix)
    out = m.forward_logits(IDS, encoded_mem=original, num_loops=4)[0]
    torch.testing.assert_close(out, m.forward_logits(IDS, encoded_mem=permuted, num_loops=4)[0], atol=3e-5, rtol=3e-5)
    assert m.frozen_h is None and m.core.role_bias is None


@torch.no_grad()
def test_bridge_transports_only_the_matched_identity():
    # Drive the learned graph with one controlled edge to isolate the identity join.
    # A route ending at position 2 can continue from 3 (same ID in another record).
    m = scratch(design=V4(reverse=False))
    mem = m.encode_episodic_memory(pool())
    graph = torch.zeros_like(mem.evidence.forward)
    graph[0, 3, 5] = 1
    mem = replace(mem, evidence=replace(mem.evidence, forward=graph))
    binding = m.cell.binding
    binding.controls.weight.zero_()
    binding.controls.bias[1] = 100
    q = torch.zeros(1, 1, 16)
    prev = torch.zeros(1, 1, 32 + 12)
    prev[..., 32 + 2] = 1
    _, linked, bias = binding.step(mem, q, prev)
    assert linked[0, 0, 32 + 5] == 1 and bias[0, 0, 0, -1] < 0
    prev.zero_()
    prev[..., 32 + 1] = 1
    _, absent, no_path = binding.step(mem, q, prev)
    assert not absent.any() and no_path[0, 0, 0, -1] > 0


@torch.no_grad()
def test_empty_evidence_and_chunk_isolation():
    m = scratch(design=V4())
    batch = pool(chunks=True)
    batch.chunk_tok_valid[:, 1] = False
    mem = m.encode_episodic_memory(batch)
    query = torch.randn(1, 7, 16)
    read, history, bias = m.cell.binding.step(mem, query, None)
    assert not mem.evidence.matrix[1].any()
    assert not read[:, 4:].any() and not history[:, 4:].any() and not bias[1].any()
    altered = history.clone()
    altered[:, :4] = 1
    again, _, _ = m.cell.binding.step(mem, query, altered)
    assert not again[:, 4:].any()
    assert m.forward_logits(IDS, encoded_mem=mem, num_loops=4)[0].isfinite().all()


@torch.no_grad()
def test_read_controls_and_direction():
    m = scratch(design=V4())
    mem = m.encode_episodic_memory(pool())
    ev = mem.evidence

    # The odds relative to the null action transpose before row normalization.
    def odds(x):
        return x / (1 - x.sum(-1, keepdim=True))

    torch.testing.assert_close(odds(ev.forward), odds(ev.reverse).transpose(1, 2), rtol=1e-4, atol=1e-5)
    query = torch.randn(1, 2, 16)
    binding = m.cell.binding
    _, state, _ = binding.step(mem, query, None)
    _, normal, bias = binding.step(mem, query, state)
    for flag in ("reverse", "bridge", "support"):
        control = scratch(design=replace(V4(), **{flag: False}))
        _, alt, b = control.cell.binding.step(mem, query, state)
        if flag == "support":
            torch.testing.assert_close(b[..., :-1], bias[..., :-1])
            assert not b[..., -1].any() and bias[..., -1].abs().sum() > 0
        else:
            assert not torch.allclose(normal, alt)


@torch.no_grad()
def test_cached_causal_and_expansion():
    m = scratch(design=V4())
    mem = m.encode_episodic_memory(pool())
    opts = dict(encoded_mem=mem, num_loops=4, use_cache=True)
    full = m.forward_logits(IDS, rows=ROWS, **opts)[0]
    prefix, cache, _ = m.forward_logits(IDS[:, :4], rows=ROWS, **opts)
    torch.testing.assert_close(prefix, full[:, :4], atol=3e-5, rtol=3e-5)
    opts["encoded_mem"] = mem.expand_batch(2)
    tail = m.forward_logits(IDS[:, 4:].expand(2, -1), past_cache=cache.expand_batch(2), **opts)[0]
    torch.testing.assert_close(tail, full[:, 4:].expand_as(tail), atol=3e-5, rtol=3e-5)
    assert cache.cursors[0].bank.cursor == 1


def gradients(m, checkpoint):
    device = m.cell.P.weight.device
    ids = IDS.to(device)
    m.zero_grad()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss, _ = m.compute_loss(
            ids,
            ids.roll(-1, 1),
            rows=ROWS,
            mem_batch=pool(chunks=True).to(device),
            checkpoint_loops=checkpoint,
            num_loops=4,
        )
    assert loss.isfinite()
    loss.backward()
    result = {k: p.grad.clone() for k, p in m.cell.binding.named_parameters()}
    assert all(g.isfinite().all() and g.norm() > 0 for g in result.values())
    return result


def test_gradient_replay():
    m = scratch(design=V4()).train()
    with torch.no_grad():
        m.cell.O_rel.weight.normal_(std=0.1)
        m.cell.O_mem.weight.normal_(std=0.1)
    torch.testing.assert_close(gradients(m, True), gradients(m, False), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
def test_cuda_checkpoint_backward():
    m = scratch(design=V4()).cuda().train()
    with torch.no_grad():
        m.cell.O_rel.weight.normal_(std=0.1)
        m.cell.O_mem.weight.normal_(std=0.1)
    gradients(m, True)


def test_pristine_checkpoint_and_mesu(tmp_path, monkeypatch):
    tok = tmp_path / "fixture"
    tok.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    path = tmp_path / "v4.pt"
    meta = runtime.initialize(path, tok, design=V4(reverse=False))
    assert meta["schema"] == "unified-liquid-v4"
    with pytest.raises(FileExistsError):
        runtime.initialize(path, tok, design=V4())
    m = runtime.load_initial(path, "BACA")
    assert not m.design.reverse and _fingerprint(m) == meta["state_sha256"]
    assert not any(name.startswith("binding.") for name in MESU(m).params)
    joint = runtime.Joint(m)
    joint.save(tmp_path / "joint.pt")
    restored = runtime.Joint.restore(tmp_path / "joint.pt", arm="BACA", stream="")
    assert restored.model.design == m.design and _fingerprint(restored.model) == _fingerprint(m)


def test_no_derived_supervision_or_unmatched_budgets():
    for step in range(4):
        for e in visible_batch(step, 8, 4):
            assert e.scope.split == "train" and f"{e.prompt} {e.answer}." in e.records
    stats = {name: dict.fromkeys(BUDGET, 1) for name in ("U", "D", "V4")}
    check_budget(stats)
    for k in BUDGET:
        with pytest.raises(ValueError, match="Unmatched"):
            check_budget({**stats, "V4": {**stats["V4"], k: 2}})


def test_frozen_probe_and_snapshot_guards(tmp_path):
    lines = [f"The {w} has the {w}. The color for the {w} is {w}.\n" for w in (*COLORS, *PEOPLE, *ITEMS)]
    tok = DevelopmentalTokenizer.train(lines * 16, vocab_size=768, min_frequency=2)
    model = fresh("V4", 1702)
    stats = dict(
        seed=1702, arm="V4", parameters=1998077, tokenizer=TOKENIZER, loops=LOOPS, fingerprint=_fingerprint(model)
    )
    path = tmp_path / "V4.pt"
    torch.save(dict(stats=stats, weights=model.state_dict()), path)
    restored, _ = restore(tmp_path, "V4")
    result = probe(restored, tok, 2)
    assert result["fingerprint"] == stats["fingerprint"] and result["matrix_changes"] == 2
    assert result["matrix_rank_min"] > 1
    assert set(result["controls"]) == {"full", "without_bridge", "without_support", "without_reverse"}
    torch.save(dict(stats={**stats, "fingerprint": "invalid"}, weights=model.state_dict()), path)
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        restore(tmp_path, "V4")
