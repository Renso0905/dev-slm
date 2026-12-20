"""Paired revision, bounded replay and development-only language routing."""

import numpy as np
import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V418
from dev_slm_liquid.contexts import Bank, Event, Evidence
from dev_slm_liquid.language_v418 import WIDTH, clean_words, documents, windows
from dev_slm_liquid.model import scratch
from dev_slm_liquid.revision import LIMIT, Record
from dev_slm_liquid.score_v418 import branch, cycle
from dev_slm_liquid.semantics import StoryVectors
from dev_slm_liquid.study_v412 import fresh, validate_facts
from dev_slm_liquid.transfer_v418 import prompts


def sample(action, value, uid="a", name="fan", correction=False):
    event = Event(
        uid, 0, 4, 1, name, action, "indicator", value, correction=correction, subject=(1, 2), action_span=(2, 3)
    )
    x = torch.arange(256).float().sin() * (1 if value else -1)
    address = torch.zeros(16)
    address[int(action == "east")] = 1
    return Evidence(event, x, (42,), torch.ones(32) / 32**0.5, address)


def test_revision_confirmation_and_capacity():
    a = sample("east", True)
    b = sample("west", False)
    record = Record().update(a).update(b)
    proposal = sample("east", False)
    provisional = record.update(proposal)
    assert provisional.confirmed is record.confirmed
    assert provisional.pending.outcome is False
    assert provisional.update(a).pending is None
    assert provisional.update(proposal).confirmed[0].outcome is False
    changed = provisional.update(sample("west", True))
    assert [w.outcome for w in changed.confirmed] == [False, True]
    assert changed.pending is None
    forced = record.update(sample("east", False, correction=True))
    assert forced.confirmed[0].outcome is False and forced.confirmed[1] is record.confirmed[1]
    for j in range(10):
        provisional = provisional.update(sample(str(j), True))
    assert len(provisional.confirmed) == LIMIT and provisional.pending is None


@torch.inference_mode()
def test_scoped_revision_rebuild_and_eviction():
    m = scratch("BACA", gain=0.125, design=V418(subject_capacity=2))
    bank = Bank(Scope("local", "development"))
    x, y = ((42,), "fan"), ((42,), "desk")
    for i, name in enumerate(("fan", "desk")):
        bank.observe(m.cell, sample("east", True, f"p{i}", name))
        bank.observe(m.cell, sample("west", False, f"q{i}", name))
    old = bank.current.subjects.copy()
    fork = bank.fork()
    fork.observe(m.cell, sample("west", True, "r"))
    assert fork.current.subjects[x] is old[x]
    assert bank.current.records[x].pending is None
    fork.observe(m.cell, sample("east", False, "s"))
    assert fork.current.subjects[y] is old[y]
    assert bank.current.subjects[x] is old[x] and fork.current.subjects[x] is not old[x]
    clean = Bank(bank.scope)
    clean.observe(m.cell, sample("east", False, "a"))
    clean.observe(m.cell, sample("west", True, "b"))
    torch.testing.assert_close(fork.current.subjects[x], clean.current.subjects[x], atol=0, rtol=0)
    fork.observe(m.cell, sample("east", True, "t", "lamp"))
    assert y not in fork.current.records and set(fork.current.records) == set(fork.current.subjects)


def test_budget_and_runtime(tmp_path, monkeypatch):
    m = scratch("BACA", gain=0.125, design=V418())
    assert m.counts()["inference_total"] == 2009665
    assert 2009665 + 8192 * (WIDTH + 1) < 2500000
    assert _fingerprint(m) == _fingerprint(fresh("v417", 1701))
    tok = tmp_path / "tok"
    tok.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    path = tmp_path / "fresh.pt"
    assert runtime.initialize(path, tok, design=V418())["schema"] == "unified-liquid-v4.1.8"
    assert runtime.load_initial(path, "BACA").design == V418()
    with pytest.raises(ValueError):
        V418(adaptive_revision=1)


def test_document_filter_and_story_boundaries(tmp_path):
    assert clean_words("One friendly child.")
    assert not clean_words("A bunny sees a hare.")
    assert not clean_words("A bunny visits. The rabbit waits.")
    assert not clean_words("The item the person saw is here.")
    bad = tmp_path / "bad"
    bad.write_bytes(b"unverified")
    with pytest.raises(ValueError):
        documents(bad)
    for permuted in (True, False):
        for distance, (left, right) in enumerate(windows(np.arange(9), np.array([3, 6]), permuted), 1):
            assert len(left) == len(right) == 9 - 2 * distance
            assert np.array_equal(left < 3, right < 3)


def profiles(device="cpu"):
    keys = torch.tensor([[0, 0, 0, 20], [0, 0, 0, 21], [0, 0, 30, 31]])
    vectors = torch.zeros(3, WIDTH)
    vectors[0, 0] = vectors[2, 0] = vectors[1, 1] = 1
    return StoryVectors(keys, vectors).to(device)


def check_visibility(device):
    table = profiles(device)
    src = torch.tensor([[40, 20, 21]], device=device)
    ids = torch.tensor([[40, 30, 31]], device=device)
    visible = torch.tensor([[[1, 0, 1], [1, 1, 0], [1, 1, 1]]], dtype=torch.bool, device=device)
    source = src == 40
    seen = source[:, None].expand(-1, 3, -1).clone()
    phrase = torch.zeros(1, 3, 3, dtype=torch.bool, device=device)
    phrase[0, 0, 1:] = True
    result = table.aliases(ids, src, visible, source, phrase, seen)
    assert not result[:, :2].any() and result[0, -1].tolist() == [False, True, False]
    seen[:, :, 2] = True
    assert not table.aliases(ids, src, visible, source, phrase, seen).any()


def test_lookup_is_causal_and_literal_match_wins():
    check_visibility("cpu")
    table = profiles()
    ids = torch.tensor([[30, 31, 40]])
    src = torch.tensor([[40, 20, 21]])
    visible = torch.ones(1, 1, 3, dtype=torch.bool)
    scores = table.category(ids, src, visible, src == 40, src != 40)
    assert scores[0, 0, 1] == scores[0, 0, 2]
    with pytest.raises(ValueError):
        StoryVectors(torch.ones(2, 4, dtype=torch.long), torch.zeros(2, WIDTH))


@pytest.mark.gpu
def test_cuda_lookup():
    check_visibility("cuda")


def test_new_world_labels_are_external_to_generation():
    for generator in (branch, cycle):
        rows = list(generator(19600))
        assert len(rows) == 8 and len({r.answer for r in rows}) == 2
        with pytest.raises(ValueError):
            validate_facts(rows)
        for row in rows:
            edges = {(s.split()[1], s.split()[2]): s.split()[-1][:-1] for s in row.records}
            words = row.prompt.split()
            current = words[words.index("met") - 1]
            for verb in words[words.index("met") :]:
                current = edges[current, verb]
            assert current == row.answer
    pair = prompts(("keeps", "watched"))
    assert pair[0][0].records == pair[1][0].records
    assert pair[0][0].prompt != pair[1][0].prompt


def test_scorecard_rejects_mismatched_extension():
    from dev_slm_liquid.report_v418 import check_depth
    from dev_slm_liquid.score_v417 import PROBES

    stats = dict.fromkeys(PROBES, 120)
    stats.update(branch=40, cycle=40, person=40, item=40, color=40, joint=40)
    check_depth(stats)
    for name in ("cycle", "branch", "joint"):
        with pytest.raises(ValueError):
            check_depth({**stats, name: 41})


def test_ambiguous_category_defers():
    table = profiles()
    # Token 21 is a visible separator and cannot be the anchored subject.
    ids = torch.tensor([[30, 31, 21, 30, 31, 40]])
    src = torch.tensor([[40, 20, 21]])
    visible = torch.ones(1, 1, 6, dtype=torch.bool)
    source = src != 21
    end = src != 40
    assert table.category(ids, src, visible, source, end).abs().sum() == 0
    assert table.category(ids[:, 3:], src, visible[:, :, 3:], source, end)[0, 0, 1] > 0


def test_portable_reader_and_integrity(tmp_path, monkeypatch):
    import hashlib

    from dev_slm_liquid import bundle_v418
    from dev_slm_liquid.language_v418 import PREFIX

    model = scratch("BACA", gain=0.125, design=V418())
    fp = _fingerprint(model)
    monkeypatch.setattr(bundle_v418, "reader", lambda *args: (model, {"fingerprint": fp}))
    keys = torch.tensor([[0, 0, 0, 20], [0, 0, 0, 21]])
    vectors = torch.eye(2, WIDTH)
    stats = dict(
        mode="stories",
        prefix=PREFIX,
        fingerprint=hashlib.sha256(keys.numpy().tobytes() + vectors.numpy().tobytes()).hexdigest(),
    )
    torch.save(dict(keys=keys, vectors=vectors, stats=stats), tmp_path / "stories.pt")
    path = bundle_v418.export(tmp_path, tmp_path, 1701)
    restored = bundle_v418.load_bundle(path)
    assert restored.design.adaptive_revision and restored.cell.binding.walk.stories.pooled
    data = torch.load(path, weights_only=True)
    data["language"]["vectors"].zero_()
    torch.save(data, path)
    with pytest.raises(ValueError):
        bundle_v418.load_bundle(path)
