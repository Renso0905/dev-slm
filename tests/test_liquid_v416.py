"""Causal selection, full-path replay and matched study controls for #60."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V416
from dev_slm_liquid.score_v416 import COUNTS, check_diagnostics, compare_assignments, depth_groups, validate
from dev_slm_liquid.study_v412 import SELECT_ARMS, fresh, validate_facts
from dev_slm_liquid.trajectory import dual_objective

RECORDS = ((70, 20, 30, 35, 21, 71), (70, 20, 31, 35, 22, 71), (70, 21, 32, 35, 23, 71), (70, 23, 33, 24, 71))
IDS = torch.tensor([[20, 30, 35, 32, 33, 51, 52]])


def pool(chunks=False):
    store = TokenIdEpisodicStore(max_episodes=len(RECORDS))
    pages = [store.add_episode(str(i), list(row)) for i, row in enumerate(RECORDS)]
    groups = [pages[:2], pages[2:]] if chunks else [pages]
    return pack_chunk_episodes(store, [groups], chunk_size=4 if chunks else 8, k_mem=24)


def test_variants_initialization_and_schema(tmp_path, monkeypatch):
    reference = fresh("v415", 1701).state_dict()
    tok = tmp_path / "tok"
    tok.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    for arm in SELECT_ARMS:
        m = fresh(arm, 1701)
        assert m.counts()["inference_total"] == sum(p.numel() for p in m.parameters()) == COUNTS[arm] < 2_500_000
        assert m.design.subject_capacity == 16
        state = m.state_dict()
        assert all(torch.equal(state[k], p) for k, p in reference.items())
        path = tmp_path / f"{arm}.pt"
        assert runtime.initialize(path, tok, design=m.design)["schema"] == "unified-liquid-v4.1.6"
        assert runtime.load_initial(path, "BACA").design == m.design
    with pytest.raises(ValueError):
        V416(readout="D")


@pytest.mark.parametrize("arm", SELECT_ARMS)
@torch.inference_mode()
def test_causal_trajectory_including_cache_and_chunks(arm):
    m = fresh(arm, 1701)
    before = _fingerprint(m)
    options = dict(encoded_mem=m.encode_episodic_memory(pool()), num_loops=4, use_cache=True, pointer_features=True)
    selector = m.cell.binding.selector
    with patch.object(selector, "forward", wraps=selector.forward) as traced:
        full = m.forward_hidden(IDS, **options)[0]
        passes = traced.call_args.args[0]
        assert passes.shape == (1, 7, 4, 32 + 24)
        # The newest state comes first. Pass one survives the next two hops.
        assert passes[0, -1, :, 32:].argmax(-1).tolist() == [21, 21, 16, 4]
    assert m.pointer.last_read is None and m.pointer.selection is None
    prefix, cache, _ = m.forward_hidden(IDS[:, :3], **options)
    tail = m.forward_hidden(IDS[:, 3:], past_cache=cache, **options)[0]
    torch.testing.assert_close(torch.cat((prefix, tail), 1), full, atol=5e-5, rtol=5e-5)
    with patch.object(selector, "control", "first"):
        first = m.forward_hidden(IDS, **options)[0]
    with patch.object(selector, "control", "last"):
        last = m.forward_hidden(IDS, **options)[0]
    assert first[0, -1, 256:].argmax() == 4 and last[0, -1, 256:].argmax() == 21
    torch.testing.assert_close(first[..., :256], last[..., :256])
    options["encoded_mem"] = m.encode_episodic_memory(pool(chunks=True))
    h = m.forward_hidden(IDS, **options)[0]
    assert h.shape == full.shape and h.isfinite().all()
    with patch.object(selector, "control", "last"):
        raw = m.forward_hidden(IDS, **options)[0]
    # No subject from the second chunk was queried.
    torch.testing.assert_close(h[:, 4:], raw[:, 4:])
    assert _fingerprint(m) == before


@torch.inference_mode()
def test_selection_is_content_based_and_repeats_do_not_vote():
    m = fresh("v416a", 1701)
    binding = m.cell.binding
    mem = m.encode_episodic_memory(pool())
    passes = torch.zeros(1, 7, 2, 56)
    passes[:, :, 0, 32 + 4] = 1
    passes[:, :, 1, 32 + 16] = 1

    def read(p):
        return binding.selector(p, binding.walk, mem, IDS, m.embedder.emb, None)

    result = read(passes)
    assert result[0, 2, 4] > 0.9 and result[0, 3, 16] > 0.9
    with patch.object(binding.selector, "control", "hard"):
        one = read(passes)
        assert one[0, 2, 4] == 1 and one[0, 3, 16] == 1
        with pytest.raises(ValueError):
            binding.selector.train()
            read(passes)
        binding.selector.eval()
    torch.testing.assert_close(result, read(passes.flip(2)))
    torch.testing.assert_close(result, read(passes[:, :, [1, 1, 0, 1]]))


def test_dual_objective_trains_best_and_confident_error():
    p = torch.tensor([[[0.8, 0.2], [0.01, 0.99], [0.6, 0.4]]], requires_grad=True)
    loss = dual_objective(p, torch.tensor([0]))
    torch.testing.assert_close(loss, -torch.tensor([0.8, 0.01]).log().mean())
    loss.backward()
    assert p.grad[0, 0, 0] < 0 and p.grad[0, 1, 0] < 0 and p.grad[0, 2].abs().sum() == 0


def gradients(arm, device, replay):
    m = fresh(arm, 1701).to(device).train()
    x = IDS.to(device)
    y = torch.full_like(x, -100)
    y[:, 2] = 21
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        loss, metrics = m.compute_loss(x, y, mem_batch=pool().to(device), num_loops=4, checkpoint_loops=replay)
    assert ("dual_pass" in metrics) == (arm == "v416c")
    loss.backward()
    grads = [p.grad for k, p in m.cell.binding.named_parameters() if k.startswith(("selector.", "walk.codes."))]
    assert len(grads) == (2 if arm == "v416a" else 4)
    assert all(g is not None and g.isfinite().all() and g.norm() > 0 for g in grads)
    return grads


@pytest.mark.parametrize("arm", SELECT_ARMS)
def test_checkpoint_replay(arm):
    torch.testing.assert_close(gradients(arm, "cpu", False), gradients(arm, "cpu", True), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("arm", SELECT_ARMS)
def test_gpu_backward(arm):
    gradients(arm, "cuda", True)


def test_no_training_on_depth_variants_and_no_reference_substitution():
    groups = depth_groups()
    assert len(groups) == 3 and all(len(group) == 8 for group in groups)
    for col in zip(*groups, strict=True):
        assert len({c[0].records for c in col}) == 1
        assert len({c[0].answer for c in col}) == 3
        for c in col:
            with pytest.raises(ValueError):
                validate_facts(c)
    archive = json.loads(Path("reports/bi_liquid_v415.json").read_text())
    stats = dict(
        archive["schedule"],
        arm="v415",
        seed=1701,
        parameters=COUNTS["v415"],
        stream=archive["stream"],
        fingerprint=archive["runs"]["1701_v415"]["fingerprint"],
    )
    validate(stats, "specific", 1701, archive)
    for key in ("stream", "seed", "arm", "fingerprint", "steps", "parameters"):
        with pytest.raises(ValueError):
            validate({**stats, key: None}, "specific", 1701, archive)


def test_reversing_synonym_mapping_is_disjoint():
    gold = torch.tensor([[20, 20, 20], [21, 21, 21], [21, 21, 21], [20, 20, 20]])
    pred = gold.clone()
    pred[:, 1] = gold[[1, 0, 3, 2], 1]
    pred[:, 2] = 20
    assert compare_assignments(pred, gold) == {"intended": 1, "reversed": 1}
    with pytest.raises(ValueError):
        compare_assignments(pred, gold.fill_(20))


def test_unmatched_query_terms_reach_latent_relation_codes():
    # Both queries share the same subject. Neither extra word occurs in the pool.
    inputs = torch.tensor([[20, 52], [20, 56]])
    for arm in ("v416a", "v416b"):
        model = fresh(arm, 1701)
        walk = model.cell.binding.walk
        mem = model.encode_episodic_memory(pool())
        paths = [walk(mem, x[None], model.embedder.emb, 2, None, None, torch.zeros(1, 2, 24)) for x in inputs]
        assert torch.equal(paths[0][:, 0], paths[1][:, 0])
        assert torch.equal(paths[0][:, 1], paths[1][:, 1]) == (arm == "v416a")


def test_reject_incomplete_or_impossible_diagnostics():
    trajectory = {
        name: dict(any_pass=40, selected=39)
        for name in ("person", "item", "color", "reworded", "synonym", "renamed_composed")
    }
    hard = dict(person=30, item=34, color=38, joint=29, reworded=109, composed=113, renamed_composed=86)
    check_diagnostics(dict(pointer=trajectory, hard=hard))
    with pytest.raises(ValueError):
        check_diagnostics(dict(pointer=trajectory, hard={**hard, "joint": 31}))
    with pytest.raises(ValueError):
        check_diagnostics(dict(pointer={**trajectory, "person": dict(any_pass=41, selected=0)}, hard=hard))
    with pytest.raises(ValueError):
        check_diagnostics(dict(pointer={}, hard=hard))
