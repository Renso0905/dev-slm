"""CPU + local RTX 3080 GPU tests for M0 DenseBaselineLM and M1 RecursiveSLM."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from dev_slm.config import (
    DENSE_BASELINES,
    RECURSIVE_M3_TIERS,
    RECURSIVE_TIERS,
    DenseBaselineConfig,
    RecursiveSlmConfig,
    estimate_dense_params,
    estimate_recursive_params,
)
from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.model import CUDAGraphCoreRunner, DenseBaselineLM, RecursiveSLM
from dev_slm.train import HybridMuonAdamW


@pytest.mark.parametrize("tier", ["M0-2M", "M0-5M", "M0-10M"])
def test_dense_m0_exact_parameter_count_matches_blueprint(tier: str) -> None:
    cfg = DENSE_BASELINES[tier]
    model = DenseBaselineLM(cfg)
    expected = estimate_dense_params(cfg)
    actual_inf = sum(p.numel() for p in model.inference_parameters())
    actual_train = sum(p.numel() for p in model.parameters())
    assert actual_inf == expected["inference_total"]
    assert actual_train == expected["train_total"]


@pytest.mark.parametrize("tier", ["2M", "5M", "10M"])
def test_recursive_m1_exact_parameter_count_matches_blueprint(tier: str) -> None:
    cfg = replace(RECURSIVE_TIERS[tier], use_episodic_memory=False)
    model = RecursiveSLM(cfg)
    expected = estimate_recursive_params(cfg)
    actual_inf = sum(p.numel() for p in model.inference_parameters())
    actual_train = sum(p.numel() for p in model.parameters())
    assert actual_inf == expected["inference_total"]
    assert actual_train == expected["train_total"]


def test_entry_lora_zero_init_and_merge_equivalence() -> None:
    cfg = RecursiveSlmConfig(
        tier="tiny", d_model=64, d_emb=16, d_ff=128, n_q_heads=2, n_kv_heads=1, lora_rank=4, head_dim=32, vocab_size=128
    )
    model = RecursiveSLM(cfg).eval()
    ids = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        logits_init, _, _ = model.forward_logits(ids, num_loops=4)
        # Mutate lora_b so Entry-Only LoRA is active on Loop 1, then verify merged == unmerged.
        for p in model.core.lora_b.values():
            p.normal_(0.0, 0.05)
        logits_unmerged, _, _ = model.forward_logits(ids, num_loops=4)
        assert not torch.allclose(logits_init, logits_unmerged)

        model.core.merge_entry_lora_for_inference()
        logits_merged, _, _ = model.forward_logits(ids, num_loops=4)
        assert torch.allclose(logits_unmerged, logits_merged, atol=1e-5)


def test_recursive_kv_cache_matches_full_forward_exact() -> None:
    cfg = RecursiveSlmConfig(
        tier="tiny", d_model=64, d_emb=16, d_ff=128, n_q_heads=2, n_kv_heads=1, lora_rank=4, head_dim=32, vocab_size=128
    )
    model = RecursiveSLM(cfg).eval()
    ids = torch.randint(0, 128, (1, 20))
    prefix_len = 14
    with torch.no_grad():
        full_logits, _, _ = model.forward_logits(ids, num_loops=5)
        pref_logits, cache, loops_run = model.forward_logits(ids[:, :prefix_len], num_loops=5, use_cache=True)
        assert cache is not None and loops_run == 5
        tail_logits, _, _ = model.forward_logits(ids[:, prefix_len:], num_loops=5, past_cache=cache, use_cache=False)
        combined = torch.cat([pref_logits, tail_logits], dim=1)
        assert torch.allclose(full_logits, combined, atol=1e-4)


def test_full_bptt_gradients_flow_to_prelude_lora_gates_and_mtp() -> None:
    cfg = RecursiveSlmConfig(
        tier="tiny", d_model=64, d_emb=16, d_ff=128, n_q_heads=2, n_kv_heads=1, lora_rank=4, head_dim=32, vocab_size=128
    )
    model = RecursiveSLM(cfg).train()
    ids = torch.randint(0, 128, (2, 32))
    ntp = torch.randint(0, 128, (2, 32))
    ntp[:, :10] = -100  # test masked prefix slices (no NaN!)
    mtp = torch.randint(0, 128, (2, 3, 32))
    mtp[:, :, :10] = -100
    allow = torch.from_numpy(build_prefix_lm_allow_mask(32, 10))

    loss, metrics = model.compute_loss(
        ids, ntp, mtp, num_loops=4, attention_allow_mask=allow, chunk_tokens=16, checkpoint_loops=True
    )
    assert torch.isfinite(loss)
    assert metrics["num_loops"] == 4.0
    loss.backward()

    assert model.prelude.wq.weight.grad is not None and model.prelude.wq.weight.grad.abs().sum() > 0
    assert model.core.lora_b["wq"].grad is not None and model.core.lora_b["wq"].grad.abs().sum() > 0
    assert model.g_alpha.grad is not None and model.g_alpha.grad.abs().sum() > 0
    assert model.g_beta.grad is not None and model.g_beta.grad.abs().sum() > 0
    assert all(h.weight.grad is not None and h.weight.grad.abs().sum() > 0 for h in model.mtp_heads)


@pytest.mark.parametrize("tier", ["M3-5M", "M3-10M", "M3-10M-V8K"])
def test_m3_exact_parameter_count_and_optimizer_partition(tier: str) -> None:
    cfg = RECURSIVE_M3_TIERS[tier]
    model = RecursiveSLM(cfg)
    expected = estimate_recursive_params(cfg)
    assert sum(p.numel() for p in model.inference_parameters()) == expected["inference_total"]
    assert sum(p.numel() for p in model.parameters()) == expected["train_total"]
    muon_p, adamw_d, adamw_nd = model.parameter_groups_for_optim()
    all_ids = [id(p) for p in (*muon_p, *adamw_d, *adamw_nd)]
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == {id(p) for p in model.parameters()}
    assert all(p.ndim == 2 for p in muon_p)
    optim = HybridMuonAdamW(model, lr=1e-3, weight_decay=0.1)
    assert sum(optim.param_counts.values()) == expected["train_total"]


def test_m3_prope_relational_head_gated_lora_deepsup_jepa_and_self_rho_grads() -> None:
    cfg = RecursiveSlmConfig(
        tier="tiny_m3",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=128,
        max_seq_len=64,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=8,
        use_context_gated_lora=True,
    )
    model = RecursiveSLM(cfg).train()
    assert model.rope.rotary_dim == 12
    assert model.core.n_sensory_kv_heads == 1
    assert model.g_alpha.shape == (1,)
    # Populate lora_b (normally zero-init on step 0) so Loops 2..R context-gate receives live gradients on step 1+.
    with torch.no_grad():
        for p in model.core.lora_b.values():
            p.normal_(0.0, 0.05)

    ids = torch.randint(0, 128, (2, 32))
    ntp = torch.randint(0, 128, (2, 32))
    ntp[:, :13] = -100
    mtp = torch.randint(0, 128, (2, 3, 32))
    mtp[:, :, :13] = -100
    allow = torch.from_numpy(build_prefix_lm_allow_mask(32, 10))
    ref_nll = torch.full((2, 32), 2.0)
    floor = torch.full((2, 32), 0.8)

    loss, metrics = model.compute_loss(
        ids,
        ntp,
        mtp,
        num_loops=4,
        attention_allow_mask=allow,
        deep_supervision=True,
        deep_sup_weight=0.3,
        jepa_weight=0.1,
        prefix_len=10,
        ntp_ref_nll=ref_nll,
        ntp_weight_floor=floor,
        chunk_tokens=16,
        checkpoint_loops=True,
    )
    assert torch.isfinite(loss)
    assert "deep_sup_loss" in metrics and "jepa_loss" in metrics
    loss.backward()

    assert model.jepa_pred is not None and model.jepa_pred.weight.grad is not None
    assert model.jepa_pred.weight.grad.abs().sum() > 0
    assert model.core.w_rel_sym is not None and model.core.w_rel_sym.weight.grad is not None
    assert model.core.w_rel_sym.weight.grad.abs().sum() > 0
    assert model.core.rel_sym_bank is not None and model.core.rel_sym_bank.grad is not None
    assert model.core.rel_sym_bank.grad.abs().sum() > 0
    assert model.core.w_ctx_gate is not None and model.core.w_ctx_gate.weight.grad is not None
    assert model.core.w_ctx_gate.weight.grad.abs().sum() > 0

    # Verify weighted CE normalizes by sum(w_t): uniform weight_floor=0.5 equals unweighted CE.
    model.eval()
    with torch.no_grad():
        l_unw, _ = model.compute_loss(ids, ntp, mtp, num_loops=2, chunk_tokens=16, checkpoint_loops=False)
        l_uni, _ = model.compute_loss(
            ids,
            ntp,
            mtp,
            num_loops=2,
            chunk_tokens=16,
            checkpoint_loops=False,
            ntp_weight_floor=torch.full_like(ref_nll, 0.5),
            mtp_weight_floor=torch.full((2, 3, 32), 0.5),
        )
        assert torch.allclose(l_unw, l_uni, atol=1e-5)


def test_dense_m0_prefix_lm_and_kv_cache_parity() -> None:
    cfg = DenseBaselineConfig(
        tier="tiny", n_layers=3, d_model=64, d_emb=16, d_ff=128, n_q_heads=2, n_kv_heads=1, head_dim=32, vocab_size=128
    )
    model = DenseBaselineLM(cfg).eval()
    ids = torch.randint(0, 128, (1, 18))
    with torch.no_grad():
        full_logits, _ = model.forward_logits(ids)
        pref_logits, kvs = model.forward_logits(ids[:, :12], use_cache=True)
        tail_logits, _ = model.forward_logits(ids[:, 12:], past_kvs=kvs, use_cache=False)
        assert torch.allclose(full_logits, torch.cat([pref_logits, tail_logits], dim=1), atol=1e-4)


@pytest.mark.gpu
def test_gpu_10m_vram_ceiling_and_cudagraph_bs1_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    device = torch.device("cuda")

    # 1. Verify BS=1 CUDAGraph parity on 2M RecursiveSLM (R=10, T=128)
    m2 = RecursiveSLM(RECURSIVE_TIERS["2M"]).to(device).eval()
    ids = torch.randint(0, 4096, (1, 128), device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x0 = m2.embedder.embed(ids)
        x_pre, v0, _ = m2.prelude(x0, m2.rope, is_causal=True, return_v0=True)
        assert v0 is not None
        h_eager = x_pre
        for r in range(10):
            h_eager, _ = m2._core_loop_step(h_eager, x_pre, v0, None, loop_idx=r)

    runner = CUDAGraphCoreRunner(m2, seq_len=128, dtype=torch.bfloat16)
    h_graph = runner.run_core(x_pre, v0, num_loops=10)
    assert torch.allclose(h_eager.float(), h_graph.float(), atol=2e-2, rtol=2e-2)

    # 2. Verify 10M R=8 B=32 T=1024 full BPTT + checkpointed MTP CE fits safely under 3.5 GB VRAM
    del m2, runner, x0, x_pre, v0, h_eager, h_graph
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    m10 = RecursiveSLM(RECURSIVE_TIERS["10M"]).to(device).train()
    inp = torch.randint(0, 4096, (32, 1024), device=device)
    ntp = torch.randint(0, 4096, (32, 1024), device=device)
    mtp = torch.randint(0, 4096, (32, 3, 1024), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = m10.compute_loss(inp, ntp, mtp, num_loops=8, chunk_tokens=4096, checkpoint_loops=True)
    loss.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    assert peak_gb < 3.5, f"10M R=8 B=32 peak VRAM exceeded 3.5 GB budget: {peak_gb:.2f} GB"


def _make_tier1_tiny_cfg(*, use_episodic_memory: bool = False) -> RecursiveSlmConfig:
    return RecursiveSlmConfig(
        tier="tiny_tier1",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=128,
        max_seq_len=128,
        mem_key_dim=16,
        use_episodic_memory=use_episodic_memory,
        use_null_mem_bias=use_episodic_memory,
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


def test_tier1_exact_param_counts_and_optimizer_partition_with_3d_convs() -> None:
    cfg = _make_tier1_tiny_cfg(use_episodic_memory=True)
    model = RecursiveSLM(cfg)
    expected = estimate_recursive_params(cfg)
    assert sum(p.numel() for p in model.inference_parameters()) == expected["inference_total"]
    assert sum(p.numel() for p in model.parameters()) == expected["train_total"]
    assert model.g_beta is None
    assert model.w_depth_q is not None and model.depth_norm is not None

    muon_p, adamw_d, adamw_nd = model.parameter_groups_for_optim()
    muon_ids = {id(p) for p in muon_p}
    decay_ids = {id(p) for p in adamw_d}
    no_decay_ids = {id(p) for p in adamw_nd}

    assert all(p.ndim == 2 for p in muon_p)
    for blk in (model.prelude, model.core, model.coda):
        assert blk.w_attn_gate is not None and id(blk.w_attn_gate.weight) in decay_ids
        assert blk.canon_a is not None and id(blk.canon_a.weight) in no_decay_ids
        assert blk.canon_c is not None and id(blk.canon_c.weight) in no_decay_ids
        assert id(blk.canon_a.weight) not in muon_ids and id(blk.canon_c.weight) not in muon_ids
    assert id(model.w_depth_q) in no_decay_ids
    assert id(model.depth_norm.weight) in no_decay_ids


def test_tier1_kv_cache_prefill_decode_parity_with_canon_and_loop_attn_res() -> None:
    cfg = _make_tier1_tiny_cfg(use_episodic_memory=False)
    model = RecursiveSLM(cfg).eval()
    with torch.no_grad():
        for p in model.core.lora_b.values():
            p.normal_(0.0, 0.05)
        assert model.w_depth_q is not None
        model.w_depth_q.normal_(0.0, 0.2)

        # 1. Multi-step incremental decode parity across Prefix-LM mask + >W loops (R=6 > W=4).
        ids = torch.randint(0, 128, (1, 18))
        allow_full = torch.from_numpy(build_prefix_lm_allow_mask(18, 8))
        full_logits, _, _ = model.forward_logits(ids, num_loops=6, attention_allow_mask=allow_full)

        allow_pref = torch.from_numpy(build_prefix_lm_allow_mask(11, 8))
        pref_logits, cache, loops_run = model.forward_logits(
            ids[:, :11], num_loops=6, attention_allow_mask=allow_pref, use_cache=True
        )
        assert cache is not None and loops_run == 6
        assert cache.prelude_conv is not None and cache.coda_conv is not None
        assert cache.core_convs is not None and len(cache.core_convs) == 6

        step_logits: list[torch.Tensor] = [pref_logits]
        cur_cache = cache
        for t in range(11, 18):
            sl, cur_cache, _ = model.forward_logits(
                ids[:, t : t + 1], num_loops=6, past_cache=cur_cache, use_cache=True
            )
            assert cur_cache is not None
            step_logits.append(sl)
        decoded_logits = torch.cat(step_logits, dim=1)
        assert torch.allclose(full_logits, decoded_logits, atol=1e-4)

        # 2. expand_batch() multi-choice tail scoring parity.
        b_tail = ids[:, 11:].expand(3, -1).clone()
        b_tail[1, 0] = (b_tail[1, 0] + 1) % 128
        b_tail[2, 2] = (b_tail[2, 2] + 3) % 128
        full_batch = torch.cat([ids[:, :11].expand(3, -1), b_tail], dim=1)
        allow_batch = torch.from_numpy(build_prefix_lm_allow_mask(18, 8))
        ref_batch, _, _ = model.forward_logits(full_batch, num_loops=6, attention_allow_mask=allow_batch)
        tail_batch, _, _ = model.forward_logits(
            b_tail, num_loops=6, past_cache=cache.expand_batch(3), use_cache=False
        )
        assert torch.allclose(ref_batch[:, 11:, :], tail_batch, atol=1e-4)

        # 3. Short prefill edge case where prefix_len < canon_kernel_size - 1 (2 < 3).
        short_ids = torch.randint(0, 128, (1, 7))
        short_full, _, _ = model.forward_logits(short_ids, num_loops=5)
        sp_logits, short_cache, _ = model.forward_logits(short_ids[:, :2], num_loops=5, use_cache=True)
        assert short_cache is not None
        st_logits, _, _ = model.forward_logits(short_ids[:, 2:], num_loops=5, past_cache=short_cache, use_cache=False)
        assert torch.allclose(short_full, torch.cat([sp_logits, st_logits], dim=1), atol=1e-4)


def test_tier1_depth_extrapolation_r4_to_r12_and_bptt_grads() -> None:
    cfg = _make_tier1_tiny_cfg(use_episodic_memory=False)
    model = RecursiveSLM(cfg).train()
    ids = torch.randint(0, 128, (2, 24))
    ntp = torch.randint(0, 128, (2, 24))
    ntp[:, :8] = -100
    mtp = torch.randint(0, 128, (2, 3, 24))
    mtp[:, :, :8] = -100
    allow = torch.from_numpy(build_prefix_lm_allow_mask(24, 8))

    # Depth extrapolation across R=4..12 (beyond W=4 window) produces finite logits.
    model.eval()
    with torch.no_grad():
        for r in (4, 6, 8, 12):
            logits, _, loops_run = model.forward_logits(ids, num_loops=r, attention_allow_mask=allow)
            assert loops_run == r
            assert torch.isfinite(logits).all()

    # Verify full BPTT gradient flow on step 0 and step 1 (when w_depth_q != 0 -> depth_norm gets grads).
    model.train()
    optim = HybridMuonAdamW(model, lr=1e-3, weight_decay=0.1)
    for step_idx in range(2):
        optim.zero_grad()
        loss, _ = model.compute_loss(
            ids, ntp, mtp, num_loops=6, attention_allow_mask=allow, chunk_tokens=16, checkpoint_loops=True
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert model.w_depth_q is not None and model.w_depth_q.grad is not None
        assert model.w_depth_q.grad.abs().sum() > 0
        for blk in (model.prelude, model.core, model.coda):
            assert blk.w_attn_gate is not None and blk.w_attn_gate.weight.grad is not None
            assert blk.w_attn_gate.weight.grad.abs().sum() > 0
            assert blk.canon_a is not None and blk.canon_a.weight.grad is not None
            assert blk.canon_a.weight.grad.abs().sum() > 0
            assert blk.canon_c is not None and blk.canon_c.weight.grad is not None
            assert blk.canon_c.weight.grad.abs().sum() > 0
        if step_idx == 1:
            assert model.depth_norm is not None and model.depth_norm.weight.grad is not None
            assert model.depth_norm.weight.grad.abs().sum() > 0
        optim.step()


@pytest.mark.gpu
def test_gpu_tier1_m3_vram_and_cudagraph_core_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    device = torch.device("cuda")

    cfg = _make_tier1_tiny_cfg(use_episodic_memory=False)
    m_tiny = RecursiveSLM(cfg).to(device).eval()
    with torch.no_grad():
        assert m_tiny.w_depth_q is not None
        m_tiny.w_depth_q.normal_(0.0, 0.25)
    ids = torch.randint(0, 128, (1, 128), device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x0 = m_tiny.embedder.embed(ids)
        x_pre, v0, _ = m_tiny.prelude(x0, m_tiny.rope, is_causal=True, return_v0=True)
        assert v0 is not None
        h_eager = x_pre
        recent: list[torch.Tensor] = []
        for r in range(8):
            h_eager, _, _ = m_tiny._core_loop_step_cached(
                h_eager, x_pre, v0, None, loop_idx=r, recent_states=recent
            )
            recent.append(h_eager)
            if len(recent) > cfg.loop_attn_res_window:
                recent = recent[-cfg.loop_attn_res_window :]

    runner = CUDAGraphCoreRunner(m_tiny, seq_len=128, dtype=torch.bfloat16)
    h_graph = runner.run_core(x_pre, v0, num_loops=8)
    assert torch.allclose(h_eager.float(), h_graph.float(), atol=3e-2, rtol=3e-2)

    del m_tiny, runner, x0, x_pre, v0, h_eager, h_graph, recent
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    m_v8k = RecursiveSLM(RECURSIVE_M3_TIERS["M3-10M-V8K"]).to(device).train()
    inp = torch.randint(0, 8192, (16, 1024), device=device)
    ntp = torch.randint(0, 8192, (16, 1024), device=device)
    mtp = torch.randint(0, 8192, (16, 3, 1024), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = m_v8k.compute_loss(inp, ntp, mtp, num_loops=8, chunk_tokens=4096, checkpoint_loops=True)
    loss.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    assert peak_gb < 5.0, f"M3-10M-V8K B=16 L=1024 R=8 peak VRAM exceeded 5.0 GB: {peak_gb:.2f} GB"
