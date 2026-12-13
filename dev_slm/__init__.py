"""Developmental Small Language Model (dev-slm) package."""

from __future__ import annotations

from dev_slm.config import (
    DENSE_BASELINES,
    RECURSIVE_TIERS,
    DenseBaselineConfig,
    RecursiveSlmConfig,
    estimate_dense_params,
    estimate_recursive_params,
)

__all__ = [
    "DENSE_BASELINES",
    "DenseBaselineConfig",
    "RECURSIVE_TIERS",
    "RecursiveSlmConfig",
    "estimate_dense_params",
    "estimate_recursive_params",
]
