"""Tests for disjoint teach_episodes LoRA adaptation and M2 frozen-store eval backend."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.eval import (
    TeachAdaptConfig,
    TorchSlmEvalBackend,
    adapt_model_on_teach_choices,
    adapt_model_on_teach_pairs,
)
from dev_slm.eval.teach_adapt import _compute_step_lr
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
    base_pre_w = base.prelude.wq.weight.detach().clone()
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
    # With freeze_prelude=True (default), adapted model keeps Prelude lexical weights untouched.
    assert torch.equal(adapted.prelude.wq.weight, base_pre_w)
    assert stats["final_loss"] < stats["first_loss"]
    assert "_teach_lora_a" not in adapted.core._modules
    assert "_teach_lora_b" not in adapted.core._modules


def test_teach_adapt_cosine_schedule_early_stop_and_merge_parity() -> None:
    # Verify warmup + cosine decay boundaries.
    lr0 = _compute_step_lr(0, 20, 1e-3, warmup_frac=0.1, min_lr_ratio=0.1)
    lr_peak = _compute_step_lr(1, 20, 1e-3, warmup_frac=0.1, min_lr_ratio=0.1)
    lr_end = _compute_step_lr(20, 20, 1e-3, warmup_frac=0.1, min_lr_ratio=0.1)
    assert abs(lr0 - 5e-4) < 1e-9
    assert abs(lr_peak - 1e-3) < 1e-9
    assert abs(lr_end - 1e-4) < 1e-9

    tok = DevelopmentalTokenizer.train(_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny_m1",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=128,
        use_episodic_memory=False,
    )
    base = RecursiveSLM(cfg).eval()
    eps = [
        _ChoiceEp("TASK: MATCH IDENTICAL\nSAMPLE: wolf\nARRAY:\n1. wolf\n2. bear\nANSWER:", ("wolf", "bear"), 0),
        _ChoiceEp("TASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER:", ("tree", "park"), 1),
    ]
    shared_kwargs = dict(
        lora_rank=4,
        lora_alpha=8.0,
        steps=40,
        batch_size=2,
        lr=8e-3,
        eval_loops=3,
        early_stop_loss=0.35,
        min_steps=4,
        seed=11,
    )
    merged, stats_m = adapt_model_on_teach_choices(
        base, tok, eps, TeachAdaptConfig(**shared_kwargs, merge_lora=True), device="cpu"
    )
    unmerged, stats_u = adapt_model_on_teach_choices(
        base, tok, eps, TeachAdaptConfig(**shared_kwargs, merge_lora=False), device="cpu"
    )
    assert stats_m["stopped_early"] == 1.0
    assert stats_m["steps_run"] < 40.0
    assert stats_m == stats_u
    assert "_teach_lora_a" not in merged.core._modules
    assert "_teach_lora_a" in unmerged.core._modules

    b_m = TorchSlmEvalBackend(merged, tok, device="cpu", eval_loops=3, use_amp_bf16=False)
    b_u = TorchSlmEvalBackend(unmerged, tok, device="cpu", eval_loops=3, use_amp_bf16=False)
    p = eps[0].prompt
    conts = (" wolf\n", " bear\n")
    sm = b_m.score_continuations(p, conts)
    su = b_u.score_continuations(p, conts)
    assert max(abs(a - b) for a, b in zip(sm, su, strict=True)) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraphEvalRunner parity test")
def test_cuda_graph_eval_runner_matches_eager_m1_and_m2() -> None:
    tok = DevelopmentalTokenizer.train(_CORPUS, vocab_size=512, min_frequency=2)
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=32)
    store.ingest_texts(["park contains grove .", "grove contains tree ."], tok)
    prompt = "EXAMPLE:\npark contains grove .\nTASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER:"
    conts = (" tree\n", " park\n", " wolf\n", " bear\n")

    for use_mem in (False, True):
        cfg = RecursiveSlmConfig(
            tier="tiny_gpu",
            d_model=64,
            d_emb=16,
            d_ff=128,
            n_q_heads=2,
            n_kv_heads=1,
            lora_rank=4,
            head_dim=32,
            vocab_size=tok.vocab_size,
            max_seq_len=256,
            mem_key_dim=32,
            use_episodic_memory=use_mem,
        )
        model = RecursiveSLM(cfg).cuda().eval()
        active_store = store if use_mem else None
        b_eager = TorchSlmEvalBackend(
            model,
            tok,
            device="cuda",
            eval_loops=4,
            episodic_store=active_store,
            use_amp_bf16=False,
            use_cuda_graph=False,
        )
        b_graph = TorchSlmEvalBackend(
            model,
            tok,
            device="cuda",
            eval_loops=4,
            episodic_store=active_store,
            use_amp_bf16=False,
            use_cuda_graph=True,
        )
        se = b_eager.score_continuations(prompt, conts)
        sg = b_graph.score_continuations(prompt, conts)
        assert max(abs(a - b) for a, b in zip(se, sg, strict=True)) < 1e-4


@pytest.mark.gpu
def test_gpu_cuda_graph_eval_runner_matches_eager_with_tier1_upgrades() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    tok = DevelopmentalTokenizer.train(_CORPUS, vocab_size=512, min_frequency=2)
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=32)
    store.ingest_texts(["park contains grove .", "grove contains tree ."], tok)
    prompt = "EXAMPLE:\npark contains grove .\nTASK: MATCH IDENTICAL\nSAMPLE: park\nARRAY:\n1. tree\n2. park\nANSWER:"
    conts = (" tree\n", " park\n", " wolf\n", " bear\n")

    cfg = RecursiveSlmConfig(
        tier="tiny_tier1_gpu",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=tok.vocab_size,
        max_seq_len=256,
        mem_key_dim=32,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=8,
        use_context_gated_lora=True,
        use_gated_attention=True,
        use_canon_layers=True,
        canon_kernel_size=4,
        use_loop_attn_res=True,
        loop_attn_res_window=4,
    )
    model = RecursiveSLM(cfg).cuda().eval()
    with torch.no_grad():
        assert model.w_depth_q is not None
        model.w_depth_q.normal_(0.0, 0.25)

    b_eager = TorchSlmEvalBackend(
        model,
        tok,
        device="cuda",
        eval_loops=6,
        episodic_store=store,
        use_amp_bf16=False,
        use_cuda_graph=False,
    )
    b_graph = TorchSlmEvalBackend(
        model,
        tok,
        device="cuda",
        eval_loops=6,
        episodic_store=store,
        use_amp_bf16=False,
        use_cuda_graph=True,
    )
    se = b_eager.score_continuations(prompt, conts)
    sg = b_graph.score_continuations(prompt, conts)
    assert max(abs(a - b) for a, b in zip(se, sg, strict=True)) < 1e-4


