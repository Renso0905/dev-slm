"""Verify locked v1.2 scaling ladder invariants and exact parameter budgets."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dev_slm.config import (
    DENSE_BASELINES,
    RECURSIVE_M3_TIERS,
    RECURSIVE_TIERS,
    estimate_dense_params,
    estimate_recursive_params,
)


@pytest.mark.parametrize(
    ("tier", "expected_inf_millions", "expected_train_millions"),
    [
        ("2M", 2.000, 2.050),
        ("5M", 4.886, 4.996),
        ("10M", 9.624, 9.821),
    ],
)
def test_recursive_tier_parameter_budgets(
    tier: str, expected_inf_millions: float, expected_train_millions: float
) -> None:
    cfg = RECURSIVE_TIERS[tier]
    counts = estimate_recursive_params(cfg)
    assert round(counts["inference_total"] / 1e6, 3) == expected_inf_millions
    assert round(counts["train_total"] / 1e6, 3) == expected_train_millions
    # Tied embeddings stay <= 14% of inference parameters on every tier.
    assert counts["tied_emb"] / counts["inference_total"] <= 0.14


def test_m1_without_episodic_memory_is_strictly_smaller() -> None:
    for tier, expected_m1_millions in (("2M", 1.934), ("5M", 4.787), ("10M", 9.492)):
        m1_cfg = replace(RECURSIVE_TIERS[tier], use_episodic_memory=False)
        counts = estimate_recursive_params(m1_cfg)
        assert counts["episodic"] == 0
        assert round(counts["inference_total"] / 1e6, 3) == expected_m1_millions


@pytest.mark.parametrize(
    ("tier", "expected_inf_millions"),
    [
        ("M0-2M", 1.974),
        ("M0-5M", 4.945),
        ("M0-10M", 9.625),
    ],
)
def test_dense_baseline_parameter_budgets(tier: str, expected_inf_millions: float) -> None:
    cfg = DENSE_BASELINES[tier]
    counts = estimate_dense_params(cfg)
    assert round(counts["inference_total"] / 1e6, 3) == expected_inf_millions


@pytest.mark.parametrize(
    ("tier", "ceiling_millions"),
    [
        ("M3-5M", 5.0),
        ("M3-10M", 10.0),
        ("M3-10M-V8K", 10.0),
    ],
)
def test_m3_tier_parameter_budgets_and_train_only_jepa(tier: str, ceiling_millions: float) -> None:
    cfg = RECURSIVE_M3_TIERS[tier]
    counts = estimate_recursive_params(cfg)
    assert counts["inference_total"] < ceiling_millions * 1e6
    assert counts["tied_emb"] / counts["inference_total"] <= 0.14
    assert counts["jepa_train_only"] == cfg.d_model * cfg.d_model
    assert counts["train_total"] == counts["inference_total"] + counts["mtp_train_only"] + counts["jepa_train_only"]


def test_m3_10m_v8k_tier1_upgrades_and_exact_param_deltas() -> None:
    v8k = RECURSIVE_M3_TIERS["M3-10M-V8K"]
    assert v8k.use_gated_attention is True
    assert v8k.use_canon_layers is True
    assert v8k.canon_kernel_size == 4
    assert v8k.use_loop_attn_res is True
    assert v8k.loop_attn_res_window == 4

    base = replace(
        v8k,
        use_gated_attention=False,
        use_canon_layers=False,
        use_loop_attn_res=False,
    )
    base_inf = estimate_recursive_params(base)["inference_total"]
    g1_inf = estimate_recursive_params(replace(base, use_gated_attention=True))["inference_total"]
    canon_inf = estimate_recursive_params(replace(base, use_canon_layers=True))["inference_total"]
    loop_res_inf = estimate_recursive_params(replace(base, use_loop_attn_res=True))["inference_total"]
    v8k_counts = estimate_recursive_params(v8k)

    # +12,288 (G1 across 3 blocks), +12,288 (Canon-A/C across 3 blocks), +1,024 - 512 (Loop-AttnRes replacing g_beta)
    assert g1_inf - base_inf == 3 * v8k.d_model * v8k.n_q_heads
    assert canon_inf - base_inf == 3 * 2 * v8k.d_model * v8k.canon_kernel_size
    assert loop_res_inf - base_inf == v8k.d_model
    assert v8k_counts["inference_total"] == base_inf + 12_288 + 12_288 + 512
    assert v8k_counts["inference_total"] < 10_000_000

    with pytest.raises(ValueError, match="canon_kernel_size"):
        replace(base, use_canon_layers=True, canon_kernel_size=0).validate()
    with pytest.raises(ValueError, match="loop_attn_res_window"):
        replace(base, use_loop_attn_res=True, loop_attn_res_window=0).validate()
