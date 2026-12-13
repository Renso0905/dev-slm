"""CPU + local RTX 3080 GPU tests for M0 DenseBaselineLM and M1 RecursiveSLM."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from dev_slm.config import (
    DENSE_BASELINES,
    RECURSIVE_TIERS,
    DenseBaselineConfig,
    RecursiveSlmConfig,
    estimate_dense_params,
    estimate_recursive_params,
)
from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.model import CUDAGraphCoreRunner, DenseBaselineLM, RecursiveSLM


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
