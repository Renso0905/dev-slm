"""Verify locked v1.2 scaling ladder invariants and exact parameter budgets."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dev_slm.config import (
    DENSE_BASELINES,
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
