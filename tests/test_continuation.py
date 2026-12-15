"""Invariants of the integrated checkpoint, training stream and paired comparison."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from dev_slm.architecture import build_reader
from dev_slm.config import RecursiveSlmConfig
from dev_slm.eval.continuation import compare_runs
from dev_slm.eval.recursive_reader import RecursiveReader
from dev_slm.eval.session import SessionReader
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.model import RecursiveSLM
from dev_slm.model.context_field import ContextField
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import (
    HISTORY,
    PREFIX,
    TARGET,
    WINDOW,
    filter_sources,
    history_cache,
    next_loss,
    supervised_window,
)


def tiny():
    tok = DevelopmentalTokenizer.train(
        ["Quartz follows linen. Cedar meets cobalt."] * 16, vocab_size=512, min_frequency=2
    )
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
        max_seq_len=1024,
        use_episodic_memory=True,
        rope_fraction=0.75,
        use_canon_layers=True,
        memory_policy="m4_m7",
    )
    return RecursiveSLM(cfg).eval(), tok


def test_checkpoint_selects_reader_without_implicit_disk_access(tmp_path):
    model, tok = tiny()
    path = tmp_path / "ckpt.pt"
    for integrated in [False, True]:
        cfg = asdict(model.cfg)
        if not integrated:
            del cfg["memory_policy"], cfg["memory_calls"]
        torch.save(dict(arch="m3", model_cfg=cfg, model_state_dict=model.state_dict()), path)
        loaded, _ = load_checkpoint_model(path)
        reader = build_reader(loaded, tok)
        assert type(reader) is (RecursiveReader if integrated else TorchSlmEvalBackend)
        assert list(tmp_path.iterdir()) == [path]
        if integrated:
            with build_reader(loaded, tok, session_path=tmp_path / "explicit.sqlite") as session:
                assert isinstance(session, SessionReader)
    with pytest.raises(ValueError):
        replace(model.cfg, use_episodic_memory=False).validate()


def test_batch_field_matches_independent_samples_after_overflow():
    model, tok = tiny()
    history = torch.randint(tok.vocab_size, (2, HISTORY))
    batched = ContextField(model, 2)
    batched.ingest_batch(history)
    assert batched.positions == 512 and batched.compactions == 1
    for i, row in enumerate(history):
        single = ContextField(model, 2)
        single.ingest(row)
        for a, b in zip(batched.cache.core_kvs, single.cache.core_kvs, strict=True):
            for x, y in zip(a, b, strict=True):
                torch.testing.assert_close(x[i : i + 1], y, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError):
        batched.ingest_batch(history[:1])


def test_training_label_alignment_and_no_lookahead():
    seq = torch.arange(WINDOW)[None]
    inp, labels, allow = supervised_window(seq, (3, 4, 5, 6))
    assert inp[0, :PREFIX].tolist() == list(range(HISTORY, HISTORY + PREFIX))
    assert labels[0].tolist() == list(range(WINDOW - TARGET, WINDOW))
    assert inp[0, -TARGET].item() == 6
    assert torch.equal(inp[:, 1 - TARGET :], labels[:, :-1])
    assert allow[:PREFIX, :PREFIX].all() and not allow[:PREFIX, PREFIX:].any()
    assert not allow[PREFIX:].triu(diagonal=PREFIX + 1).any()


def test_training_gradients_through_reader_not_history():
    model, tok = tiny()
    w = torch.randint(tok.vocab_size, (2, WINDOW))
    past = history_cache(model, w[:, :HISTORY], 2, True)
    assert not past.prelude_kv[0].requires_grad
    model.train()
    loss = next_loss(model, *supervised_window(w, tok.reg_ids), loops=2, cache=past)
    loss.backward()
    assert torch.isfinite(loss) and model.core.wq.weight.grad.abs().sum() > 0


def test_self_window_exclusion_and_rejected_mismatched_plans():
    store = TokenIdEpisodicStore()
    store.add_episode("first.", [4, 5, 6, 7])
    store.add_episode("second.", [9, 10, 11, 12])
    assert filter_sources(store, [0, 1], np.arange(8)) == [1]

    def arm(key):
        return dict(name=key, checkpoint="base", protocol={}, training=dict(source_sha256="base", plan_sha256=key))

    with pytest.raises(ValueError, match="plan_sha256"):
        compare_runs({key: arm(key) for key in ["before", "control", "integrated"]})
