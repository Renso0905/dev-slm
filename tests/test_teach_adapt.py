"""Tests for disjoint teach_episodes LoRA adaptation and M2 frozen-store eval backend."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.eval import (
    TeachAdaptConfig,
    TorchSlmEvalBackend,
    adapt_model_on_teach_choices,
    adapt_model_on_teach_pairs,
)
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer


@dataclass(frozen=True)
class _ChoiceEp:
    prompt: str
    choices: tuple[str, ...]
    target_index: int

_CORPUS = [
    "park contains grove .",
    "grove contains tree .",
    "bear is bigger than wolf .",
    "TASK: MATCH IDENTICAL\nSAMPLE: wolf\nARRAY:\n1. wolf\n2. bear\nANSWER: wolf",
    "TASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER: park",
] * 25


def test_teach_lora_adaptation_reduces_loss_without_mutating_base_model() -> None:
    tok = DevelopmentalTokenizer.train(_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny_m2",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=128,
        mem_key_dim=32,
        use_episodic_memory=True,
    )
    base = RecursiveSLM(cfg).eval()
    base_wq_before = base.core.wq.weight.detach().clone()

    teach_pairs = [
        ("TASK: MATCH IDENTICAL\nSAMPLE: wolf\nARRAY:\n1. wolf\n2. bear\nANSWER:", "wolf"),
        ("TASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER:", "park"),
    ]
    adapted, stats = adapt_model_on_teach_pairs(
        base,
        tok,
        teach_pairs,
        TeachAdaptConfig(lora_rank=4, steps=20, batch_size=2, lr=5e-3, eval_loops=3, seed=7),
        device="cpu",
    )
    # Base model must remain completely untouched.
    assert torch.equal(base.core.wq.weight, base_wq_before)
    assert stats["final_loss"] < stats["first_loss"]

    # Adapted model works seamlessly inside TorchSlmEvalBackend with a frozen M2 episodic store.
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=32)
    store.ingest_texts(["park contains grove .", "grove contains tree ."], tok)
    backend = TorchSlmEvalBackend(
        adapted, tok, device="cpu", eval_loops=3, episodic_store=store, use_amp_bf16=False
    )
    scores = backend.score_continuations(
        "TASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER:",
        (" tree<eos>", " park<eos>"),
    )
    assert len(scores) == 2
    assert all(isinstance(s, float) for s in scores)


def test_choice_set_teach_adaptation_learns_without_mutating_base() -> None:
    tok = DevelopmentalTokenizer.train(_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny_m2",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=128,
        mem_key_dim=32,
        use_episodic_memory=True,
    )
    base = RecursiveSLM(cfg).eval()
    base_w = base.core.wq.weight.detach().clone()
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=32)
    store.ingest_texts(["park contains grove .", "grove contains tree ."], tok)

    eps = [
        _ChoiceEp("TASK: MATCH IDENTICAL\nSAMPLE: wolf\nARRAY:\n1. wolf\n2. bear\nANSWER:", ("wolf", "bear"), 0),
        _ChoiceEp("TASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER:", ("tree", "park"), 1),
    ]
    adapted, stats = adapt_model_on_teach_choices(
        base,
        tok,
        eps,
        TeachAdaptConfig(lora_rank=4, steps=15, batch_size=2, lr=5e-3, eval_loops=3, seed=7),
        device="cpu",
        episodic_store=store,
    )
    assert torch.equal(base.core.wq.weight, base_w)
    assert stats["final_loss"] < stats["first_loss"]

