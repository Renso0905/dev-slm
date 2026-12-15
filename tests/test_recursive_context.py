"""M6 inference budgets and M7 cache, provenance and persistence checks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.eval.recursive_reader import RecursiveReader
from dev_slm.eval.session import SessionReader
from dev_slm.eval.torch_backend import TorchSlmEvalBackend
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.memory.journal import EpisodeJournal
from dev_slm.model import RecursiveSLM
from dev_slm.model.context_field import ContextField, FieldConfig
from dev_slm.tokenizer import DevelopmentalTokenizer

CFG = FieldConfig(anchor=2, wells=6, recent=12, block=8)
FACTS = ["jade meets amber.", "amber meets linen.", "linen meets coral.", "coral meets onyx.", "onyx meets granite."]


@pytest.fixture
def tiny():
    tok = DevelopmentalTokenizer.train(FACTS * 16, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=256,
        use_episodic_memory=True,
        rope_fraction=0.75,
        use_canon_layers=True,
    )
    return RecursiveSLM(cfg).eval(), tok


def make_store(tok):
    store = TokenIdEpisodicStore()
    for text in FACTS:
        store.add_episode(text, tok.encode(text))
    return store


def test_short_stream_exact_then_bounded(tiny):
    model, tok = tiny
    field = ContextField(model, 2, CFG)
    ids = (tok.encode(FACTS[0]) * 64)[: CFG.capacity]
    with torch.no_grad():
        _, ref, _ = model.forward_hidden(torch.tensor([ids]), num_loops=2, use_cache=True)
    field.ingest(ids)
    assert field.compactions == 0 and field.positions == len(ids)
    for got, expected in zip(field.cache.core_kvs, ref.core_kvs, strict=True):
        for x, y in zip(got, expected, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    field.ingest(ids[: CFG.block])
    size = field.state_bytes
    field.ingest(ids[: CFG.block] * 9)
    assert field.positions == CFG.capacity and field.compactions == 10 and size == field.state_bytes
    assert field.mass.shape[:3] == (4, 1, CFG.wells)
    assert (field.mass.sum(dim=2) == CFG.wells + 10 * CFG.block).all()
    assert torch.isfinite(field.keys).all() and torch.isfinite(field.values).all()
    assert field.cache.num_loops == 2
    assert model.rope.cos_cached.shape[0] == model.cfg.max_seq_len
    assert torch.equal(field.cache.prelude_kv[0][:, :, :2], ref.prelude_kv[0][:, :, :2])


def test_rephase_preserves_unrotated_channels_values_and_convolutions(tiny):
    model, tok = tiny
    field = ContextField(model, 2, CFG)
    field.ingest((tok.encode(FACTS[1]) * 20)[: CFG.capacity])
    before = field.cache
    field._compress()
    after = field.cache
    assert after.core_convs is before.core_convs
    for (k, v), (k2, v2) in zip(before.core_kvs, after.core_kvs, strict=True):
        tail = k[:, :, -CFG.recent :]
        shifted = k2[:, :, -CFG.recent :]
        assert torch.equal(shifted[..., 24:], tail[..., 24:])
        assert torch.equal(v2[:, :, -CFG.recent :], v[:, :, -CFG.recent :])
        torch.testing.assert_close(shifted.norm(dim=-1), tail.norm(dim=-1))


def test_sqlite_exact_records_slots_and_tokenizer_guard(tmp_path, tiny):
    _, tok = tiny
    path = tmp_path / "a.sqlite"
    journal = EpisodeJournal(path, tok)
    turn, ids, _ = journal.append("jade meets amber.", slot="where")
    assert list(journal.replay()) == ids
    assert journal.recall("jade")[0][0] == turn
    assert journal.recall("jade", budget=1) == []
    _, replacement, changed = journal.append("linen meets coral.", slot="where")
    assert changed and list(journal.replay()) == replacement and not journal.recall("jade")
    assert journal.db.execute("SELECT original FROM turns WHERE id=?", (turn,)).fetchone() == (FACTS[0],)
    journal.close()
    incompatible = DevelopmentalTokenizer.train(["a very different sentence"] * 20, vocab_size=512, min_frequency=2)
    with pytest.raises(ValueError, match="mismatch"):
        EpisodeJournal(path, incompatible)


@pytest.mark.parametrize("channel", ["memory", "kv"])
def test_session_reopen_correction_and_no_read_writes(tmp_path, tiny, channel):
    model, tok = tiny
    path = tmp_path / "session.sqlite"
    options = dict(config=CFG, recall_tokens=32, recall_channel=channel, eval_loops=2)
    prompt = "Question: jade?\nAnswer:"
    with SessionReader(model, tok, path, **options) as r:
        r.observe(FACTS[0], slot="origin")
        r.observe(" ".join(FACTS[2:] * 8))
        tokens = r.field.tokens
        assert r.field.compactions > 0
        scores = r.score_continuations(prompt, [" amber\n", " linen\n"])
        assert np.isfinite(scores).all() and r.last_recalled[0]["turn"] == 1
        r.generate(prompt, max_new_tokens=3)
        assert r.field.tokens == tokens and r._history_cache is None
        with pytest.raises(ValueError, match="capacity"):
            r.generate(prompt, max_new_tokens=256)
        assert r._history_cache is None
    with SessionReader(model, tok, path, **options) as r:
        assert r.field.tokens == tokens
        assert r.score_continuations(prompt, [" amber\n", " linen\n"]) == pytest.approx(scores, abs=1e-5)
        r.observe("jade meets granite.", slot="origin")
        r.score_continuations(prompt, [" amber\n", " granite\n"])
        assert all(x["turn"] != 1 for x in r.last_recalled)
        assert any(x["turn"] == 3 for x in r.last_recalled)
        assert r.field.tokens == len(list(r.journal.replay()))
    with SessionReader(model, tok, tmp_path / "other.sqlite", **options) as other:
        assert other.field.tokens == 0 and not other.journal.recall("jade")


def test_one_call_matches_direct_and_empty_query_resets(tiny):
    model, tok = tiny
    store = make_store(tok)
    opts = dict(eval_loops=2, episodic_store=store)
    direct = TorchSlmEvalBackend(model, tok, associative_retrieval=True, bind_evidence=True, **opts)
    r = RecursiveReader(model, tok, max_calls=1, **opts)
    q = "SAMPLE: jade\nARRAY:\namber\ncoral\nANSWER:"
    options = [" amber\n", " coral\n"]
    assert r.score_continuations(q, options) == pytest.approx(direct.score_continuations(q, options))
    assert len(r.trace) == 1
    assert r.score_continuations(q, []) == [] and r.trace == []
    with pytest.raises(ValueError):
        RecursiveReader(model, tok, max_calls=0)


def test_bridge_verification_fallback_and_sanitized_child(tiny, monkeypatch):
    model, tok = tiny
    store = make_store(tok)
    r = RecursiveReader(model, tok, max_calls=3, eval_loops=2, episodic_store=store)
    calls = []

    def fake(self, prompt, continuations):
        calls.append(prompt)
        if len(calls) == 1:
            self.last_query_text = "jade"
            self.last_retrieved_episodes = [{"id": 0, "text": FACTS[0]}]
            return [-2.0, -3.0]
        if len(calls) == 2:
            assert "secret" not in prompt and "ARRAY" not in prompt
            return [0.0] * len(continuations)
        assert 1 in self._selection[1]
        return [-1.5, -1.0]

    from dev_slm.memory.association import AssociationGraph

    r._association = AssociationGraph(store)
    monkeypatch.setattr(TorchSlmEvalBackend, "score_continuations", fake)
    scores = r.score_continuations("SAMPLE: jade\nARRAY:\nsecret\nANSWER:", [" amber\n", " linen\n"])
    assert len(calls) == 3 and scores == [-2.0, -3.0]
    assert not r.trace[-1]["accepted"] and r._sources() == [0] and r._selection is None
    assert len(store) == len(FACTS)


def test_session_with_frozen_graph_is_separate(tmp_path, tiny):
    model, tok = tiny
    store = make_store(tok)
    with SessionReader(
        model,
        tok,
        tmp_path / "s.sqlite",
        episodic_store=store,
        config=CFG,
        recall_tokens=32,
        eval_loops=2,
        confidence_gap=100,
    ) as r:
        r.observe("jade meets quartz.")
        assert np.isfinite(r.score_continuations("SAMPLE: jade\nANSWER:", [" amber\n", " linen\n"])).all()
        assert r.last_channel == "kv"
        assert r.last_recalled and len(r.trace) <= r.max_calls
        assert all("quartz" not in x["text"] for x in r.last_retrieved_episodes)
        assert len(store) == len(FACTS)
        r.score_continuations("Question: jade meets what?\nAnswer:", [" quartz\n", " coral\n"])
        assert r.last_channel == "memory" and not r.last_retrieved_episodes


def test_generation_verifies_revision_and_never_persists_it(tiny, monkeypatch):
    model, tok = tiny
    store = make_store(tok)
    reader = RecursiveReader(model, tok, episodic_store=store, max_calls=4, eval_loops=2)
    before = store.all_episode_ids()
    calls = []

    def generate(self, prompt, **kwargs):
        calls.append("generate")
        self.last_query_text = "jade"
        self.last_retrieved_episodes = [{"id": 0}]
        return "first" if self._selection is None else "second"

    def verify(self, prompt, continuations):
        calls.append("score")
        assert self._selection == ("jade", [0, 1])
        assert list(continuations) == [" first\n", " second\n"]
        return [-10.0, -1.0]

    def explore(reserved):
        assert reserved == 2
        return [0, 1]

    monkeypatch.setattr(TorchSlmEvalBackend, "generate", generate)
    monkeypatch.setattr(TorchSlmEvalBackend, "score_continuations", verify)
    monkeypatch.setattr(reader, "_explore", explore)
    assert reader.generate("jade") == "second"
    assert calls == ["generate", "generate", "score"]
    assert reader._selection is None and store.all_episode_ids() == before
