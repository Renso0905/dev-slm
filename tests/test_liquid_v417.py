"""Evidence action probabilities, routing boundaries and controlled language exposure."""

import json
from unittest.mock import patch

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V417
from dev_slm_liquid.context_v417 import ContextProfiles, attach, sentences
from dev_slm_liquid.evidence_output import evidence_mixture
from dev_slm_liquid.report_v417 import check_scores, exposure_budget
from dev_slm_liquid.score_v417 import PROBES, REFERENCE, transfer, validate
from dev_slm_liquid.study_v412 import facts, fresh, validate_facts
from dev_slm_liquid.verify_paths import direct_pairs

IDS = torch.tensor([[20, 30, 35, 32, 33, 51, 52]])
ROWS = ((70, 20, 30, 35, 21, 71), (70, 20, 31, 35, 22, 71), (70, 21, 32, 35, 23, 71), (70, 23, 33, 24, 71))


def pool():
    store = TokenIdEpisodicStore(max_episodes=4)
    ids = [store.add_episode(str(j), list(row)) for j, row in enumerate(ROWS)]
    return pack_chunk_episodes(store, [[ids]], chunk_size=8, k_mem=24)


def test_mixture_marginalization_and_empty_evidence():
    route = torch.tensor([[[0.4, 0.4, 0.2]]]).log()
    token = torch.tensor([[[0.9, 0.1, 0.0]]]).log()
    valid = torch.tensor([[True, True, False]])
    evidence = torch.tensor([[[0.0, 0.8, 0.1]]], requires_grad=True)
    r, p = evidence_mixture(route, token, evidence, valid)
    torch.testing.assert_close(r.exp(), torch.tensor([[[0.08, 0.88, 0.04]]]))
    torch.testing.assert_close(p.exp() * r[..., 1:2].exp(), torch.tensor([[[0.072, 0.808, 0.0]]]))
    torch.testing.assert_close(p.exp().sum(), torch.ones(()))
    (p[0, 0, 1] + r[0, 0, 1]).backward()
    assert torch.isfinite(evidence.grad).all() and evidence.grad[0, 0, 2] == 0
    for no in (torch.zeros_like(valid), valid):
        r, p = evidence_mixture(route, token, torch.zeros_like(evidence), no)
        assert torch.equal(r, route) and torch.equal(p, token)
    r, p = evidence_mixture(route, token, evidence.detach() * 5, valid)
    assert r.isfinite().all() and p.exp().isfinite().all()
    torch.testing.assert_close(r.exp().sum(), torch.ones(()))
    with pytest.raises(ValueError):
        evidence_mixture(route, token, evidence[:, :, :1], valid)


def test_v417_schema_budget_and_shared_initialization(tmp_path, monkeypatch):
    m = fresh("v417", 1701)
    assert m.counts()["inference_total"] == sum(p.numel() for p in m.parameters()) == 2009665
    assert m.design.subject_capacity == 16 and m.pointer.evidence_output
    base = fresh("v416a", 1701)
    assert not base.pointer.evidence_output and _fingerprint(m) == _fingerprint(base)
    with pytest.raises(ValueError):
        V417(readout="B")
    file = tmp_path / "tokenizer"
    file.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(file))
    path = tmp_path / "fresh.pt"
    assert runtime.initialize(path, file, design=V417())["schema"] == "unified-liquid-v4.1.7"
    assert runtime.load_initial(path, "BACA").design == V417()


@torch.inference_mode()
def test_gate_and_cached_decode():
    m = fresh("v417", 1701)
    mem = m.encode_episodic_memory(pool())
    with patch.object(m.cell.binding.selector, "control", "last"):
        opts = dict(encoded_mem=mem, num_loops=4, use_cache=True, pointer_features=True)
        h = m.forward_hidden(IDS, **opts)[0]
        a, cache, _ = m.forward_hidden(IDS[:, :3], **opts)
        b = m.forward_hidden(IDS[:, 3:], past_cache=cache, **opts)[0]
        torch.testing.assert_close(h, torch.cat((a, b), 1), atol=5e-5, rtol=5e-5)
        assert h[0, 2, 256:].argmax() == 4 and h[0, 3, 256:].argmax() == 16
        with patch.object(m.cell.binding.walk, "specific", False):
            assert m.forward_hidden(IDS, **opts)[0][0, 2, 256:].argmax() == 16
        assert m.pointer.last_read is None and m.pointer.selection is None


def gradients(device, replay):
    m = fresh("v417", 1701).to(device).train()
    x = IDS.to(device)
    y = torch.full_like(x, -100)
    y[:, 2] = 21
    y[:, 3] = 23
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        loss, _ = m.compute_loss(x, y, mem_batch=pool().to(device), num_loops=4, checkpoint_loops=replay)
    loss.backward()
    grads = [m.pointer.path_gate.weight.grad, m.cell.binding.selector.goal.weight.grad, m.pointer.router.weight.grad]
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    return grads


def test_checkpoint_gradients():
    torch.testing.assert_close(gradients("cpu", True), gradients("cpu", False), atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
def test_gpu_gradients():
    gradients("cuda", True)


class Tokenizer:
    def __init__(self):
        self.ids = {}

    def encode_word(self, word):
        if word == "split":
            return (800, 801)
        return (self.ids.setdefault(word, len(self.ids) + 30),)

    def encode(self, text):
        return [i for w in text.split() for i in self.encode_word(w)]


def test_profile_visibility_and_budget():
    tok = Tokenizer()
    profile = ContextProfiles(tok, ["split cats.", "sees cats.", "feeds fish."]).eval()
    query = torch.tensor([[800, 801]])
    src = torch.tensor([tok.encode("sees feeds")])
    mask = torch.tensor([[[True, False], [False, True], [True, True]]])
    eligible = torch.ones_like(src, dtype=torch.bool)
    for first in (True, False):
        out = profile.matches(query, src, mask, eligible, first=first)
        assert out.tolist() == [[[False, False], [False, False], [True, False]]]
        assert not profile.matches(query, src, mask, ~eligible, first=first).any()
    # Scrambled distributions can be identical for different predicates.
    # They must not broaden a verb that already appears literally.
    ambiguous = ContextProfiles(tok, ["sees cats.", "feeds cats."]).eval()
    literal = ambiguous.matches(src[:, :1], src, torch.ones(1, 1, 1, dtype=torch.bool), eligible)
    assert not literal.any()
    assert exposure_budget(tok) > 0 and list(sentences(False)) != list(sentences(True))
    m = fresh("v417", 1701)
    for mode in ("context", "scrambled"):
        exposure = attach(m, tok, mode)
        assert 0 < exposure["table_entries"] < 2500000 - m.counts()["inference_total"]
    with pytest.raises(ValueError):
        attach(m.train(), tok, "context")


def test_report_integrity_and_transfer_holdouts():
    archive = json.loads(REFERENCE.read_text())
    stats = dict(archive["schedule"], arm="v417", seed=1701, parameters=2009665, stream=archive["stream"])
    validate(stats, 1701, archive)
    with pytest.raises(ValueError):
        validate({**stats, "steps": 399}, 1701, archive)
    results = dict.fromkeys(PROBES, 120)
    results.update(person=40, item=40, color=40, joint=40)
    check_scores(results, "v417")
    with pytest.raises(ValueError):
        check_scores({**results, "joint": 39}, "v417")
    for name in ("both", "unexposed", "new_frame"):
        row = direct_pairs(9200)[0]
        changed = transfer(row, name)
        assert changed.records == row.records and changed.answer == row.answer and changed.prompt != row.prompt
        with pytest.raises(ValueError):
            validate_facts([changed])
        with pytest.raises(ValueError):
            transfer(facts(0, False)[0], name)
