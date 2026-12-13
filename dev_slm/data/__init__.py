"""Offline zero-leakage filtering, uint16 sharding, and Causal NTP / Prefix-LM collation."""

from __future__ import annotations

from dev_slm.data.collator import (
    IGNORE_INDEX,
    CollatedBatch,
    DevelopmentalCollator,
    build_prefix_lm_allow_mask,
)
from dev_slm.data.leakage_filter import (
    CROSS_SUITE_COOCCURRING_CHAIN_IDS,
    HELD_OUT_CHAIN_SPECS,
    FilterStats,
    HeldOutChainSpec,
    ZeroLeakageParaphraseFilter,
    load_held_out_chains,
)
from dev_slm.data.prepare_corpus import prepare_corpus_shards
from dev_slm.data.sharding import MemmapShardDataset, ShardWriter, write_manifest

__all__ = [
    "CROSS_SUITE_COOCCURRING_CHAIN_IDS",
    "CollatedBatch",
    "DevelopmentalCollator",
    "FilterStats",
    "HELD_OUT_CHAIN_SPECS",
    "HeldOutChainSpec",
    "IGNORE_INDEX",
    "MemmapShardDataset",
    "ShardWriter",
    "ZeroLeakageParaphraseFilter",
    "build_prefix_lm_allow_mask",
    "load_held_out_chains",
    "prepare_corpus_shards",
    "write_manifest",
]
