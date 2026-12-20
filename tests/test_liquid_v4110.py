"""Frozen query progress and held-out graph invariants (#60)."""

from collections import Counter
from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm_liquid.binding import V418
from dev_slm_liquid.model import scratch
from dev_slm_liquid.progress_v4110 import Cursor, load_bundle
from dev_slm_liquid.relations_v419 import PredicateReader
from dev_slm_liquid.score_v4110 import STARTS, branches, repeated

REGS = (3, 4, 5, 6)
EDGES = [(20, 30, 21), (21, 30, 22), (21, 31, 23), (22, 31, 24), (23, 30, 25), (24, 31, 20)]


def fixture(device="cpu", pieces=False, reverse=False):
    model = scratch("BACA", seed=1701, gain=0.125, design=V418()).eval()
    walk = model.cell.binding.walk
    continuation = torch.zeros(8192, dtype=torch.bool)
    continuation[33] = True
    walk.predicates = PredicateReader(torch.tensor([30, 31]), torch.tensor([1, 2]), torch.eye(2, 48), continuation)
    model.cursor = Cursor("both", REGS)
    model.to(device)
    store = TokenIdEpisodicStore(max_episodes=len(EDGES))
    pages = []
    for i, (src, verb, end) in enumerate(reversed(EDGES) if reverse else EDGES):
        words = [30, 33] if pieces and verb == 31 else [verb]
        pages.append(store.add_episode(str(i), [70, src, *words, 35, end, 71]))
    batch = pack_chunk_episodes(store, [[pages]], chunk_size=32, k_mem=48)
    return model, model.encode_episodic_memory(batch.to(device))


def query(*verbs, device="cpu"):
    return torch.tensor([[80, 20, *verbs, *REGS]], device=device)


def read(model, mem, ids, cache=None):
    return model.forward_hidden(
        ids, encoded_mem=mem, num_loops=4, use_cache=True, past_cache=cache, pointer_features=True
    )


def endpoint(mem, hidden):
    return mem.sources.ids[0, hidden[0, -1, 256:].argmax()].item()


@torch.inference_mode()
def check_order(device):
    for reverse in (False, True):
        m, mem = fixture(device, reverse=reverse)
        original = _fingerprint(m)
        for verbs, answer in [
            ((30,), 21),
            ((30, 30), 22),
            ((30, 30, 31), 24),
            ((30, 31, 30), 25),
            ((30, 30, 31, 31), 20),
        ]:
            ids = query(*verbs, device=device)
            full, _, _ = read(m, mem, ids)
            assert endpoint(mem, full) == answer
            before, cache, _ = read(m, mem, ids[:, :-2])
            after, _, _ = read(m, mem, ids[:, -2:], cache)
            torch.testing.assert_close(torch.cat((before, after), 1), full, atol=5e-5, rtol=5e-5)
        assert not hasattr(m, "progress") and m.pointer.selection is None
        assert _fingerprint(m) == original


def test_order_cycles_caching_and_record_permutation():
    check_order("cpu")


@pytest.mark.gpu
def test_cuda_progress():
    check_order("cuda")


@torch.inference_mode()
def test_incomplete_hidden_unknown_and_extra_words_fall_back():
    m, mem = fixture(pieces=True)
    walk = m.cell.binding.walk
    ids = query(30, 30, 33, 30)
    plan = m.cursor.plan(walk, mem, ids, ids.size(1), None)
    assert plan.depth.item() == 3 and plan.active.sum() == 1 and plan.repeated.item()
    assert endpoint(mem, read(m, mem, ids)[0]) == 25
    for bad in (ids[:, :-1], query(30, 33), query(30, 32, 30), query(30, 21, 31), query(*([30] * 5))):
        assert not m.cursor.plan(walk, mem, bad, bad.size(1), None).active.any()
    mask = torch.zeros(1, 1, ids.size(1), ids.size(1))
    mask[:, :, -1, 4] = -torch.inf
    assert not m.cursor.plan(walk, mem, ids, ids.size(1), mask).active.any()
    # Post-answer tokens cannot change the schedule at an earlier register.
    extended = torch.cat([ids, torch.tensor([[30, 31, 20]])], 1)
    extra = m.cursor.plan(walk, mem, extended, extended.size(1), None)
    assert extra.active.nonzero().tolist() == [[0, ids.size(1) - 1]]
    assert torch.equal(extra.eligible, plan.eligible)
    assert not m.cursor.plan(walk, mem, extended, 3, None).active.any()
    assert m.cursor.plan(walk, replace(mem, n_chunks=2), ids, ids.size(1), None) is None
    with pytest.raises(ValueError, match="frozen"):
        m.cursor.plan(walk.train(), mem, ids, ids.size(1), None)
    with pytest.raises(ValueError, match="arm"):
        load_bundle(None, None, arm="unknown")


@torch.inference_mode()
def test_independent_controls_and_category_fallback():
    m, mem = fixture()
    walk = m.cell.binding.walk
    ids = query(30, 31, 30)
    plan = m.cursor.plan(walk, mem, ids, ids.size(1), None)
    allowed = torch.zeros_like(plan.active[..., None].expand(-1, -1, 48))
    assert plan.restrict(allowed, 1).any() and not plan.restrict(allowed, 3).any()
    assert not replace(plan, arm="count").restrict(allowed, 1).any()
    paths = torch.ones(1, ids.size(1), 4, 48)
    selected = torch.zeros_like(paths[:, :, 0])
    assert plan.select(selected, paths).sum() == 48
    assert not replace(plan, arm="ordered").select(selected, paths).any()
    assert not replace(plan, repeated=~plan.repeated).select(selected, paths).any()
    assert not plan.select(selected, paths[:, :, :2]).any()


def test_order_pairs_share_evidence_and_require_different_answers():
    for panel in ("middle", "late", "first", "pieces"):
        for i in range(STARTS[panel], STARTS[panel] + 40):
            a, b = branches(i, panel)
            assert a.records == b.records and a.answer != b.answer
            assert Counter(a.prompt.split()) == Counter(b.prompt.split())
            for row in (a, b):
                links = {(s.split()[1], s.split()[2]): s.split()[-1][:-1] for s in row.records}
                subject, *words = row.prompt.split(" the ")[-1].split()
                for word in words:
                    subject = links[subject, word]
                assert subject == row.answer
    worlds = list(repeated(24000, 3))
    assert len(worlds) == 8 and len({r.answer for r in worlds}) == 2


def test_paired_groups_and_report_bounds():
    from dev_slm_liquid.report_v4110 import paired, validate
    from dev_slm_liquid.score_v4110 import METRICS

    row = dict(answers=80, raw=dict.fromkeys(METRICS, 80), worlds=dict.fromkeys(METRICS, 40), passed=list(range(40)))
    validate(row, 2)
    with pytest.raises(ValueError):
        validate({**row, "passed": [0] * 40}, 2)
    with pytest.raises(ValueError):
        validate({**row, "raw": {**row["raw"], "newline": 60}}, 2)
    assert paired([[1] * 40] * 3, [[0] * 40] * 3) == dict(wins=120, losses=0, points=100, interval95=[100, 100])
