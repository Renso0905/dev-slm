"""Offline zero-leakage filtering, procedural worlds, uint16 sharding, Self-RHO, and collation."""

from __future__ import annotations

from dev_slm.data.collator import (
    DEFAULT_FIM_SENTINEL_ID,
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
from dev_slm.data.prepare_corpus import (
    WSD_CURRICULUM_PRESETS,
    clean_developmental_text,
    load_entailment_lab_word_corpus_grouped,
    prepare_corpus_shards,
    prepare_wsd_curriculum_shards,
)
from dev_slm.data.procedural_qa import (
    PlainEnglishQAConfig,
    PlainEnglishQAGenerator,
)
from dev_slm.data.procedural_relations import (
    ProceduralRelationalWorldGenerator,
    ProceduralWorldConfig,
    collect_entailment_lab_banned_words,
)
from dev_slm.data.rho_weights import (
    MemmapRefNllDataset,
    build_token_freq_floor_table,
    dequantize_nll_uint8,
    quantize_nll_uint8,
    resolve_ref_nll_paths,
    score_shards_with_self_ref,
)
from dev_slm.data.sharding import MemmapShardDataset, ShardWriter, write_manifest

__all__ = [
    "CROSS_SUITE_COOCCURRING_CHAIN_IDS",
    "CollatedBatch",
    "DEFAULT_FIM_SENTINEL_ID",
    "DevelopmentalCollator",
    "FilterStats",
    "HELD_OUT_CHAIN_SPECS",
    "HeldOutChainSpec",
    "IGNORE_INDEX",
    "MemmapRefNllDataset",
    "MemmapShardDataset",
    "PlainEnglishQAConfig",
    "PlainEnglishQAGenerator",
    "ProceduralRelationalWorldGenerator",
    "ProceduralWorldConfig",
    "ShardWriter",
    "WSD_CURRICULUM_PRESETS",
    "ZeroLeakageParaphraseFilter",
    "build_prefix_lm_allow_mask",
    "build_token_freq_floor_table",
    "clean_developmental_text",
    "collect_entailment_lab_banned_words",
    "dequantize_nll_uint8",
    "load_entailment_lab_word_corpus_grouped",
    "load_held_out_chains",
    "prepare_corpus_shards",
    "prepare_wsd_curriculum_shards",
    "quantize_nll_uint8",
    "resolve_ref_nll_paths",
    "score_shards_with_self_ref",
    "write_manifest",
]
