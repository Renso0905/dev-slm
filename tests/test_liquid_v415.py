"""Mechanical and scientific controls for the v4.1.5 relation walk."""

from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V415
from dev_slm_liquid.score_v415 import rename_verbs, three_hops, validate
from dev_slm_liquid.study_v412 import WALK_ARMS, facts, fresh, validate_facts

# No English vocabulary. Same framing symbols with four independent visible edges.
RECORDS = ((70, 20, 30, 21, 71), (70, 20, 31, 22, 71), (70, 21, 32, 23, 71), (70, 23, 33, 24, 71))
IDS = torch.tensor([[20, 30, 32, 33, 51, 52, 53]])


def pool(records=RECORDS, chunks=False):
    store = TokenIdEpisodicStore(max_episodes=len(records))
    pages = [store.add_episode(str(i), list(row)) for i, row in enumerate(records)]
    groups = [pages[:2], pages[2:]] if chunks else [pages]
    return pack_chunk_episodes(store, [groups], chunk_size=4 if chunks else 8, k_mem=24)


def test_budget_and_registration(tmp_path, monkeypatch):
    reference = fresh("v414", 1701)
    for arm in WALK_ARMS:
        model = fresh(arm, 1701)
        assert model.counts()["inference_total"] == sum(p.numel() for p in model.parameters()) == 2007617
        state = model.state_dict()
        assert all(torch.equal(state[k], p) for k, p in reference.state_dict().items())
        assert model.design.subject_capacity == 16
    tok = tmp_path / "tok"
    tok.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    path = tmp_path / "initial.pt"
    assert runtime.initialize(path, tok, design=V415())["schema"] == "unified-liquid-v4.1.5"
    assert runtime.load_initial(path, "BACA").design == V415()
    with pytest.raises(ValueError):
        V415(bridge=False)


@torch.inference_mode()
def test_walk_uses_one_visible_link_per_pass():
    m = fresh("v415", 1701)
    walk = m.cell.binding.walk
    mem = m.encode_episodic_memory(pool())
    walk.control = "flat"
    fallback = torch.zeros(1, 7, 24)
    state = None
    for i, expected in enumerate((3, 13, 18, 18)):
        state = walk(mem, IDS, m.embedder.emb, 7, None, state, fallback)
        # Two equally likely first records. One terminates immediately.
        assert state[0, -1, expected] == state[0, -1, 8] == 0.5
        assert state[0, 1, 3] == 0.5  # later relations are still invisible here
        assert torch.equal(state.sum(-1), torch.ones(1, 7))
        if i == 0:
            first = state
    cut = replace(mem, evidence=replace(mem.evidence, links=torch.zeros_like(mem.evidence.links)))
    assert torch.equal(walk(cut, IDS, m.embedder.emb, 7, None, first, fallback), first)
    walk.control = "stop"
    assert torch.equal(walk(mem, IDS, m.embedder.emb, 7, None, first, fallback), first)
    walk.control = "off"
    assert torch.equal(walk(mem, IDS, m.embedder.emb, 7, None, first, fallback), fallback)


@torch.no_grad()
def test_causal_mask_chunks_and_fallback():
    m = fresh("v415", 1701)
    walk = m.cell.binding.walk
    memory = m.encode_episodic_memory(pool(chunks=True))
    fallback = torch.randn(2, 4, 24)
    route = walk(memory, IDS, m.embedder.emb, 7, None, None, fallback)
    # Chunk two contains no visible source, despite a potential join across chunks.
    assert torch.equal(route[1], fallback[1])
    assert not route[0, :, 10:].any()
    altered = IDS.clone()
    altered[0, 1] = 31
    other = walk(memory, altered, m.embedder.emb, 7, None, None, fallback)
    assert torch.equal(route[0, 0], other[0, 0])
    assert not torch.equal(route[0, 1], other[0, 1])
    mask = torch.full((1, 1, 7, 7), -torch.inf)
    mask[..., 0] = 0
    a = walk(memory, IDS, m.embedder.emb, 7, mask, None, fallback)
    b = walk(memory, altered, m.embedder.emb, 7, mask, None, fallback)
    assert torch.equal(a, b)
    blank = replace(memory, evidence=replace(memory.evidence, valid=torch.zeros_like(memory.evidence.valid)))
    assert torch.equal(walk(blank, IDS, m.embedder.emb, 7, None, None, fallback), fallback)


@torch.no_grad()
def test_cache_replay_and_record_order():
    m = fresh("v415", 1701)
    before = _fingerprint(m)
    opts = dict(encoded_mem=m.encode_episodic_memory(pool()), num_loops=4, use_cache=True, pointer_features=True)
    full = m.forward_hidden(IDS, **opts)[0]
    prefix, cache, _ = m.forward_hidden(IDS[:, :3], **opts)
    tail = m.forward_hidden(IDS[:, 3:], past_cache=cache, **opts)[0]
    torch.testing.assert_close(torch.cat((prefix, tail), 1), full, atol=4e-5, rtol=4e-5)
    opts["encoded_mem"] = m.encode_episodic_memory(pool(RECORDS[::-1]))
    reverse = m.forward_hidden(IDS, **opts)[0]
    torch.testing.assert_close(reverse[..., :256], full[..., :256], atol=4e-5, rtol=4e-5)
    assert _fingerprint(m) == before


def gradients(device, replay):
    m = fresh("unaligned415", 1701).to(device).train()
    x = IDS.to(device)
    # The first two records share a subject but compete on their relation.
    memory = pool(((70, 20, 30, 35, 21, 71), (70, 20, 31, 35, 22, 71), *RECORDS[2:]))
    y = torch.full_like(x, -100)
    y[:, 1] = 21
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        loss, _ = m.compute_loss(x, y, mem_batch=memory.to(device), num_loops=4, checkpoint_loops=replay)
    loss.backward()
    grads = [p.grad for p in m.cell.binding.walk.parameters()]
    assert all(g is not None and g.isfinite().all() and g.norm() > 0 for g in grads)
    return grads


def test_checkpoint_gradients():
    torch.testing.assert_close(gradients("cpu", False), gradients("cpu", True), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
def test_gpu_gradients():
    gradients("cuda", True)


def test_no_derived_training_answers_or_holdout_edits():
    worlds = list(three_hops(12300))
    assert len(worlds) == len({w.records for w in worlds}) == 8
    assert len({w.prompt for w in worlds}) == 1
    for row in worlds:
        current = row.prompt.split()[-4]
        for verb in ("saw", "has", "is"):
            (sentence,) = [s for s in row.records if s.startswith(f"The {current} {verb} ")]
            current = sentence.split()[-1][:-1]
        assert current == row.answer
    with pytest.raises(ValueError):
        validate_facts(worlds)
    with pytest.raises(ValueError):
        rename_verbs(facts(0, False)[0])


def test_stream_and_seed_integrity():
    common = dict(steps=400, loops=4, size=8, counts={"facts": [1]}, tokenizer="v")
    archive = dict(runs={"1_v414": {"stream": "same", "fingerprint": "old"}}, schedule=common)
    stats = dict(**common, arm="v415", seed=1, parameters=2007617, stream="same")
    validate(stats, "v415", 1, archive)
    for override in (dict(seed=2), dict(stream="other"), dict(counts={}), dict(parameters=2500000)):
        with pytest.raises(ValueError):
            validate(stats | override, "v415", 1, archive)


@torch.no_grad()
def test_specificity_requires_a_distinctive_term():
    model = fresh("v415", 1701)
    walk = model.cell.binding.walk
    memory = model.encode_episodic_memory(pool(((70, 20, 30, 35, 21, 71), (70, 21, 31, 35, 22, 71))))
    ids = torch.tensor([[20, 30, 35, 31]])
    fallback = torch.zeros(1, 4, 24)
    first = walk(memory, ids, model.embedder.emb, 4, None, None, fallback)
    assert first[0, 2, 4] == 1
    ordinary = walk(memory, ids, model.embedder.emb, 4, None, first, fallback)
    assert ordinary[0, 2, 10] == 1
    walk.control = "specific"
    focused = walk(memory, ids, model.embedder.emb, 4, None, first, fallback)
    assert focused[0, 2, 4] == 1 and focused[0, 3, 10] == 1
    with pytest.raises(ValueError):
        walk.train()(memory, ids, model.embedder.emb, 4, None, first, fallback)


def test_transfer_controls_and_incomplete_scores():
    from dev_slm_liquid.report_v415 import check_columns
    from dev_slm_liquid.score_v415 import crossed, partial_path

    a, b, c, d = crossed(9200)
    assert a.records == b.records != c.records == d.records
    assert a.answer == d.answer != c.answer == b.answer
    assert a.prompt == c.prompt != b.prompt == d.prompt
    assert rename_verbs(a).answer == a.answer
    assert "found" in rename_verbs(a).prompt and "took" in rename_verbs(b).prompt
    for row in three_hops(12300):
        one, two = (partial_path(row, i) for i in (1, 2))
        assert one.records == two.records == row.records
        assert f"The {one.answer} has the {two.answer}." in row.records
        assert f"The {two.answer} is {row.answer}." in row.records
    check_columns(dict(single=4, strict=1, columns=[1] * 4), 1, 4)
    with pytest.raises(ValueError):
        check_columns(dict(single=3, strict=1, columns=[1] * 3 + [0]), 1, 4)
