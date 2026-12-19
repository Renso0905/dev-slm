"""BACA v4.1.3 evidence routing and matched development controls."""

from dataclasses import replace

import pytest
import torch

from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import Scope
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V413
from dev_slm_liquid.contexts import Event
from dev_slm_liquid.scan import Row
from dev_slm_liquid.score_v413 import FORMS, NAMES, check, variant
from dev_slm_liquid.study_v412 import facts, fresh
from dev_slm_liquid.verify_paths import direct_pairs

IDS = torch.tensor([[45, 46, 47, 50, 41, 44, 51]])


def pool(chunks=False, swap=False):
    store = TokenIdEpisodicStore(max_episodes=4)
    a, b, c, d = [
        store.add_episode(str(i), row) for i, row in enumerate(([45, 46, 40], [45, 47, 41], [50, 42], [51, 43]))
    ]
    if swap:
        a, b = b, a
    return pack_chunk_episodes(
        store, [[[a, b], [c, d]]] if chunks else [[[a, b, c, d]]], chunk_size=4 if chunks else 8, k_mem=12
    )


def test_identity_and_budget(tmp_path, monkeypatch):
    baseline = fresh("v412", 1701)
    for arm in ("v413", "mixed413"):
        model = fresh(arm, 1701)
        assert model.counts()["inference_total"] == sum(p.numel() for p in model.parameters()) == 2_004_481
        state = model.state_dict()
        assert all(torch.equal(v, state[k]) for k, v in baseline.state_dict().items())
    tokenizer = tmp_path / "tokenizer"
    tokenizer.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tokenizer))
    path = tmp_path / "initial.pt"
    assert runtime.initialize(path, tokenizer, design=V413())["schema"] == "unified-liquid-v4.1.3"
    assert runtime.load_initial(path, "BACA").design == V413()
    with pytest.raises(ValueError):
        V413(routing="record")


@torch.no_grad()
def test_local_conjunction_and_visibility():
    model = fresh("v413", 1701)
    memory = model.encode_episodic_memory(pool(True))
    router = model.cell.binding.factors
    request = torch.zeros(1, 7, 32)
    route = router(memory, IDS, model.embedder.emb, request, None)
    assert route.shape == (2, 4, 12)
    # Both records contain 45. Only the first also contains 46.
    assert route[0, 1, 0] > route[0, 1, 3]
    assert torch.equal(route[0, :, 0], route[0, :, 2])
    ids = IDS.clone()
    ids[:, 1] = 47
    changed = router(memory, ids, model.embedder.emb, request, None)
    assert changed[0, 1, 0] < changed[0, 1, 3]
    assert torch.equal(changed[0, 0], route[0, 0])
    mask = torch.full((1, 1, 7, 7), -torch.inf)
    mask[:, :, :, 0] = 0
    assert torch.equal(
        router(memory, ids, model.embedder.emb, request, mask), router(memory, IDS, model.embedder.emb, request, mask)
    )
    other = model.encode_episodic_memory(pool(True, swap=True))
    assert torch.equal(route[1], router(other, IDS, model.embedder.emb, request, None)[1])
    void = replace(memory, evidence=replace(memory.evidence, valid=torch.zeros_like(memory.evidence.valid)))
    assert not router(void, IDS, model.embedder.emb, request, None).any()
    assert not route[1, -1].any()


@pytest.mark.parametrize("events", [False, True])
@torch.no_grad()
def test_causal_cache_and_order(events):
    m = fresh("v413", 1701)
    rows = (Row(Scope("test", "development"), (Event("read", 0, 3),)),) if events else ()
    opts = dict(encoded_mem=m.encode_episodic_memory(pool()), use_cache=True, num_loops=4, pointer_features=True)
    full = m.forward_hidden(IDS, rows=rows, **opts)[0]
    prefix, cache, _ = m.forward_hidden(IDS[:, :4], rows=rows, **opts)
    torch.testing.assert_close(prefix, full[:, :4], atol=4e-5, rtol=4e-5)
    opts["encoded_mem"] = opts["encoded_mem"].expand_batch(2)
    tail = m.forward_hidden(IDS[:, 4:].expand(2, -1), past_cache=cache.expand_batch(2), **opts)[0]
    torch.testing.assert_close(tail, full[:, 4:].expand_as(tail), atol=4e-5, rtol=4e-5)
    assert torch.equal(cache.routing_ids, IDS[:, :4])
    opts["encoded_mem"] = m.encode_episodic_memory(pool(swap=True))
    permuted = m.forward_hidden(IDS, rows=rows, **opts)[0]
    torch.testing.assert_close(permuted[..., :256], full[..., :256], atol=4e-5, rtol=4e-5)
    assert not hasattr(m, "routing_ids")


def gradients(device, replay):
    model = fresh("v413", 1701).to(device).train()
    x = IDS.to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        value, _ = model.compute_loss(
            x, x.roll(-1, 1), mem_batch=pool(True).to(device), num_loops=4, checkpoint_loops=replay
        )
    value.backward()
    grads = [p.grad for p in model.cell.binding.factors.parameters()]
    assert all(g is not None and g.norm() > 0 and g.isfinite().all() for g in grads)
    return grads


def test_checkpoint_gradients():
    torch.testing.assert_close(gradients("cpu", False), gradients("cpu", True), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
def test_gpu_factor_gradients():
    gradients("cuda", True)


def test_counterfactuals_and_split():
    assert set(NAMES).isdisjoint(NAMES.values()) and len(set(NAMES.values())) == 6
    rows = direct_pairs(9200)
    for form in FORMS:
        a, b, c, d = [variant(r, form) for r in rows]
        assert a.answer == d.answer != b.answer == c.answer
        assert a.records == b.records != c.records == d.records
        assert a.prompt == c.prompt != b.prompt == d.prompt
        assert ("owns" in a.prompt and "noticed" in b.prompt) == form.endswith("synonym")
        assert (a.records != rows[0].records) == form.startswith("renamed")
        assert all("owns" not in r and "noticed" not in r for r in a.records)
    with pytest.raises(ValueError):
        variant(facts(0, False)[0], "synonym")


def test_matched_stream_check():
    common = dict(steps=400, size=8, loops=4, counts={"facts": [1, 2, 3]}, tokenizer="t")
    archive = dict(**common, streams={"v412": "a", "mixed16": "b"}, runs={"1_v412": {"fingerprint": "p"}})
    stats = dict(**common, arm="mixed413", seed=1, parameters=2004481, stream="b", fingerprint="q")
    check(stats, "mixed413", 1, archive)
    for edit in (dict(seed=2), dict(steps=401), dict(stream="a"), dict(parameters=2500000), dict(counts={})):
        with pytest.raises(ValueError):
            check(stats | edit, "mixed413", 1, archive)
    with pytest.raises(ValueError, match="fingerprint"):
        check(dict(stats, arm="v412", stream="a", parameters=1999359), "v412", 1, archive)


@torch.no_grad()
def test_factor_controls():
    m = fresh("v413", 1701)
    memory = m.encode_episodic_memory(pool())
    router = m.cell.binding.factors
    args = memory, IDS, m.embedder.emb, torch.randn(1, 7, 32), None
    assert not router(*args, control="off").any()
    assert not torch.equal(router(*args), router(*args, control="fixed"))
    separate = router(*args, control="identity") + router(*args, control="metric")
    torch.testing.assert_close(separate, router(*args))
    with pytest.raises(ValueError):
        router(*args, control="unknown")
    with pytest.raises(ValueError):
        router.train()(*args, control="fixed")


def test_proper_name_transfer():
    from dev_slm_liquid.readout_compare import competing_pair
    from dev_slm_liquid.score_v413 import PROPER, proper_name

    for r in (*direct_pairs(9200), *competing_pair(9200)):
        new = proper_name(r)
        assert new.answer == r.answer and new.scope == r.scope
        assert not set(NAMES).intersection(new.prompt.split())
        assert not set(NAMES).intersection(" ".join(new.records).split())
        (name,) = set(PROPER.values()).intersection(new.prompt.split())
        assert sum(v.startswith(name + " ") for v in new.records) == 2
    with pytest.raises(ValueError):
        proper_name(facts(0, True)[0])


def test_partial_or_inconsistent_batteries_rejected():
    from dev_slm_liquid.score_v413 import check_scores

    direct = dict(columns=[1] * 4, single=4, strict=1)
    composed = dict(columns=[1] * 2, single=2, strict=1)
    row = dict(
        generalization=dict(
            direct=dict.fromkeys(FORMS, direct),
            composition={k: composed for k in FORMS if k != "reworded"},
        ),
        transfer_cpu=dict(proper=direct, proper_composed=composed, synonym=direct, unrelated=direct),
    )
    check_scores(row)
    with pytest.raises(ValueError, match="Incomplete"):
        check_scores(dict(row, controls_cpu={"intact": direct}))
    with pytest.raises(ValueError, match="Invalid"):
        check_scores(dict(row, transfer_cpu=dict(row["transfer_cpu"], proper=dict(direct, strict=2))))


def test_training_vocabulary_overlap_rejected():
    from dev_slm_liquid.score_v413 import check_holdouts

    class Collision:
        def encode(self, text):
            return [42]

    with pytest.raises(ValueError, match="Held-out"):
        check_holdouts(Collision())
