"""PyTorch M0 Dense Baseline and M1 Recursive SLM model family."""

from __future__ import annotations

from dev_slm.model.dense import DenseBaselineLM, DenseKVCache
from dev_slm.model.layers import (
    FastRMSNorm,
    RotaryEmbedding,
    TiedFactorizedEmbedding,
    TransformerBlock,
    checkpointed_mtp_ce_loss,
)
from dev_slm.model.recursive import (
    CUDAGraphCoreRunner,
    CUDAGraphEvalRunner,
    EncodedEpisodicMemory,
    RecursiveKVCache,
    RecursiveSLM,
)

__all__ = [
    "CUDAGraphCoreRunner",
    "CUDAGraphEvalRunner",
    "DenseBaselineLM",
    "DenseKVCache",
    "EncodedEpisodicMemory",
    "FastRMSNorm",
    "RecursiveKVCache",
    "RecursiveSLM",
    "RotaryEmbedding",
    "TiedFactorizedEmbedding",
    "TransformerBlock",
    "checkpointed_mtp_ce_loss",
]
