"""Frozen v4 intervention and readout. Use small ID-only inputs wherever possible."""

from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.compare_v4 import fresh
from dev_slm_liquid.copy_path import CopyPath, PathSources
from dev_slm_liquid.readout_compare import compare, competing_pair, competition, stress
from dev_slm_liquid.readout_trace import trace_readout
from dev_slm_liquid.session import Session
from dev_slm_liquid.supplied import COLORS, ITEMS, PEOPLE
from dev_slm_liquid.supplied_eval import NEW_ITEMS, cases, generate


@pytest.fixture(scope="module")
def tok():
    lines = [f"The {w} has the {w}. The color for the {w} is {w}.\n" for w in (*COLORS, *ITEMS, *PEOPLE, *NEW_ITEMS)]
    return DevelopmentalTokenizer.train(lines * 16, vocab_size=768, min_frequency=2)


def pool(model, *, rename=50, swap=False, chunks=1):
    store = TokenIdEpisodicStore(max_episodes=4)
    first, other = (51, rename) if swap else (rename, 51)
    rows = [[40, 60, first], [41, 60, other], [rename, 61, 70], [51, 61, 71]]
    keys = [store.add_episode(str(i), row) for i, row in enumerate(rows)]
    batch = pack_chunk_episodes(store, [[keys] * chunks], k_mem=16, chunk_size=4)
    return model.encode_episodic_memory(batch.to(model.embedder.logit_gain.device))


@torch.no_grad()
def test_join_tracks_identity_and_prompt_without_gold():
    m = fresh("V4", 1701)
    original = pool(m)
    policy = CopyPath()
    prompt = torch.tensor([[40, 61]])
    bias = policy.bind(original, prompt).sources.bias[0]
    assert not isinstance(original.sources, PathSources)
    assert bias[8] > bias[11]
    assert bias[8] > bias[7]
    changed = policy.bind(pool(m, swap=True), prompt).sources.bias[0]
    assert changed[8] < changed[11]
    assert torch.equal(policy.bind(pool(m, rename=77), prompt).sources.bias[0], bias)
    assert torch.equal(policy.bind(original, torch.tensor([[41, 61]])).sources.bias[0][[8, 11]], bias[[11, 8]])
    local = CopyPath(join=False).bind(original, prompt).sources.bias[0]
    assert local[8] == local[11]
    assert not bias[12:].any()
    assert not policy.bind(original, torch.tensor([[79]])).sources.bias.any()


@torch.no_grad()
def test_endpoint_prior_prefers_novel_terminal_over_bridge():
    model = fresh("V4", 1701)
    mem = pool(model)
    path = CopyPath(endpoint=True)
    for prompt in (torch.tensor([[40]]), torch.tensor([[40, 79]])):
        bias = path.bind(mem, prompt).sources.bias
        assert bias[0, 8] > bias[0, 2] and bias[0, 8] > bias[0, 11]
    prompt = torch.tensor([[40, 61]])
    assert torch.equal(path.bind(mem, prompt).sources.bias, CopyPath().bind(mem, prompt).sources.bias)


@torch.no_grad()
def test_suffix_respects_record_boundaries():
    m = fresh("V4", 1701)
    mem = pool(m)
    cue = CopyPath(direct=False, join=False)
    bias = cue.bind(mem, torch.tensor([[50]])).sources.bias
    assert bias[0, 3] == 0 and bias[0, 7] > 0
    assert not bias[0, 8:].any()
    with pytest.raises(ValueError):
        cue.bind(pool(m, chunks=2), torch.tensor([[50]]))
    with pytest.raises(ValueError):
        cue.bind(mem, torch.tensor([[50], [51]]))
    with pytest.raises(ValueError):
        cue.bind(pool(fresh("D", 1701)), torch.tensor([[50]]))
    assert cue.bind(None, torch.tensor([[50]])) is None


@torch.no_grad()
def test_scoring_expansion_normalization_and_null_rows():
    m = fresh("V4", 1701)
    original = pool(m)
    x = torch.randn(1, 2, 256)
    bound = CopyPath().bind(original, torch.tensor([[40, 61]]))
    with pytest.raises(ValueError):
        CopyPath().bind(bound, torch.tensor([[40, 61]]))
    a = m.pointer.scores(x, original.sources)
    b = m.pointer.scores(x, bound.sources)
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])
    assert not torch.allclose(a[1], b[1])
    torch.testing.assert_close(b[1].exp().sum(-1), torch.ones(1, 2))
    assert not b[1].exp()[:, :, 12:].any()
    src = bound.expand_batch(3).sources.select(slice(1, 3))
    assert isinstance(src, PathSources)
    torch.testing.assert_close(m.pointer.scores(x.expand(2, -1, -1), src)[1], b[1].expand(2, -1, -1))
    none = replace(src, valid=torch.zeros_like(src.valid), pairs=torch.zeros_like(src.pairs))
    empty = m.pointer.scores(x.expand(2, -1, -1), none)
    assert torch.isneginf(empty[1]).all() and (empty[0][..., 0] == 0).all()
    m.train()
    with pytest.raises(ValueError, match="frozen"):
        m.pointer.scores(x, bound.sources)


def test_frozen_interventions_and_label_independence(tok):
    m = fresh("V4", 1701)
    before = _fingerprint(m)
    rows = cases("base", 2)
    pred = generate(m, tok, rows, copy_path=CopyPath())
    assert pred == generate(m, tok, [replace(e, answer="?") for e in rows], copy_path=CopyPath())
    trace = trace_readout(m, tok, 2)
    assert all(0 <= n <= 2 for n in trace["first_action_changes"].values())
    assert 0 <= trace["means"]["pass_4_bridge_mass"] <= 1
    result = compare(m, tok, 2)
    assert result["parameters"] == 1998077
    assert result["fingerprint"] == before == trace["fingerprint"] == _fingerprint(m)
    assert "no_join" in result["additional"]
    confirmation = stress(m, tok, 2, confirm=True)
    assert confirmation["start"] == 4
    assert set(confirmation["question_mark"]) == {"unique_prior_max", "baseline", "copy_path", "endpoint"}


def test_relation_control(tok):
    for i in range(12):
        a, b = competing_pair(i)
        assert a.prompt == b.prompt and a.answer != b.answer
        assert sorted(" ".join(a.records).split()) == sorted(" ".join(b.records).split())
        assert all(x.replace(" saw ", " has ") == y.replace(" saw ", " has ") for x, y in zip(a.records, b.records))
    result = competition(fresh("V4", 1701), tok, 2)
    assert result["endpoint"]["both_correct"] <= result["endpoint"]["changed"]


def test_session_free_and_rank(tok):
    m = fresh("V4", 1701)
    scope = Scope("library", session="check")
    policy = CopyPath()
    with pytest.raises(ValueError):
        Session(m, tok, scope, copy_path=policy, fork_b=False)
    with pytest.raises(ValueError):
        Session(fresh("D", 1701), tok, scope, copy_path=policy)
    session = Session(m, tok, scope, copy_path=policy)
    with MemoryManager(tok) as manager:
        manager.publish(
            scope, [Record("book", str(i), "episodic", s, "page") for i, s in enumerate(cases("base", 1)[0].records)]
        )
        result = session.answer(scope, manager, "The color for the doctor is", max_ids=2, options=("blue", "gold"))
        assert len(result["scores"]) == 2 and 0 < result["searches"] <= 4
    assert not session.bank.slots


@pytest.mark.gpu
def test_frozen_cuda_path(tok):
    model = fresh("V4", 1701).cuda()
    rows = cases("base", 3)
    assert len(generate(model, tok, rows, copy_path=CopyPath())) == 3
    assert trace_readout(model, tok, 3)["worlds"] == 3
