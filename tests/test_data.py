"""Tests for 53-chain zero-leakage filter, uint16 sharding, and Causal NTP / Prefix-LM collation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dev_slm.data import (
    HELD_OUT_CHAIN_SPECS,
    IGNORE_INDEX,
    DevelopmentalCollator,
    FilterStats,
    MemmapShardDataset,
    ShardWriter,
    ZeroLeakageParaphraseFilter,
    build_prefix_lm_allow_mask,
    load_held_out_chains,
    prepare_corpus_shards,
)


def test_held_out_chain_snapshot_has_exact_53_chains_and_matches_live_benchmark() -> None:
    assert len(HELD_OUT_CHAIN_SPECS) == 53
    live = load_held_out_chains()
    assert len(live) == 53
    assert [(c.chain_id, c.frame, c.inverse_rel, c.nodes) for c in live] == [
        (c.chain_id, c.frame, c.inverse_rel, c.nodes) for c in HELD_OUT_CHAIN_SPECS
    ]


@pytest.mark.parametrize(
    ("sentence", "expected_prefix"),
    [
        # Combinatorial |i-j| >= 2 pairs
        ("The giant bear ran past a little fox.", "combinatorial:size_predator"),
        ("We met on monday and again on wednesday.", "combinatorial:temp_weekdays"),
        ("She felt happy and very glad today.", "combinatorial:opp_mood"),
        ("In math != means contrary to equal.", "combinatorial:coord_sym_opp"),
        ("A park often has a green leaf on the ground.", "combinatorial:hier_grove"),
        # Mutual inverse (B ... inv_cue ... A) paraphrases
        ("A wolf is smaller than a bear.", "mutual_inverse:size_predator"),
        ("A fox is < a wolf in size.", "mutual_inverse:size_predator"),
        ("Tuesday always comes after Monday.", "mutual_inverse:temp_weekdays"),
        ("The leaf grows inside the tree.", "mutual_inverse:hier_grove"),
        ("Sad is the opposite of happy.", "mutual_inverse:opp_mood"),
        ("Rabbit means the same as bunny.", "mutual_inverse:coord_rabbit"),
        ("Greater equals bigger in math.", "mutual_inverse:coord_sym_gt"),
    ],
)
def test_leakage_filter_catches_combinatorial_and_mutual_inverse_leaks(
    sentence: str, expected_prefix: str
) -> None:
    filt = ZeroLeakageParaphraseFilter()
    reason = filt.check_sentence(sentence)
    assert reason == expected_prefix


@pytest.mark.parametrize(
    "sentence",
    [
        "A cat slept quietly on the warm rug.",
        "The bear walked through the snowy woods alone.",
        "Bear is bigger than wolf in the storybook.",  # forward adjacent order, not inverse
        "Monday comes before Tuesday every week.",  # forward adjacent order
        "The child drank cold water after running.",
    ],
)
def test_leakage_filter_retains_clean_and_forward_only_sentences(sentence: str) -> None:
    filt = ZeroLeakageParaphraseFilter()
    assert filt.check_sentence(sentence) is None


def test_filter_document_removes_only_leaking_sentences_and_tracks_stats() -> None:
    filt = ZeroLeakageParaphraseFilter()
    doc = "The sun rose early. A fox is smaller than a wolf. The children played happily."
    stats = FilterStats()
    cleaned = filt.filter_document(doc, stats=stats)
    assert cleaned == "The sun rose early. The children played happily."
    assert stats.total_sentences == 3
    assert stats.retained_sentences == 2
    assert stats.dropped_mutual_inverse == 1
    assert stats.dropped_combinatorial == 0


def test_shard_writer_and_memmap_roundtrip(tmp_path: Path) -> None:
    writer = ShardWriter(tmp_path, split="train", max_tokens_per_shard=100)
    tokens = list(range(250))
    writer.add_tokens(tokens)
    shards = writer.finalize()
    assert len(shards) == 3
    assert writer.total_tokens == 250

    ds = MemmapShardDataset(shards, window_len=25)
    assert len(ds) == 10
    assert ds[0].tolist() == list(range(25))
    assert ds[4].tolist() == list(range(100, 125))


def test_causal_ntp_collator_inserts_reg_and_masks_reg_targets() -> None:
    seq_len = 64
    reg_ids = (3, 4, 5, 6)
    period_id = 50
    raw = np.arange(100, 100 + seq_len + 1, dtype=np.int64)
    raw[[12, 26, 40]] = period_id

    collator = DevelopmentalCollator(
        seq_len=seq_len,
        reg_ids=reg_ids,
        boundary_token_ids=(period_id,),
        mtp_k=4,
        min_reg_insertions=2,
        max_reg_insertions=3,
        seed=7,
    )
    batch = collator.collate_batch([raw, raw], force_mode="causal_ntp")
    assert batch.mode == "causal_ntp"
    assert batch.attention_allow_mask is None
    assert batch.input_ids.shape == (2, seq_len)
    assert batch.ntp_labels.shape == (2, seq_len)
    assert batch.mtp_labels.shape == (2, 3, seq_len)

    # Every inserted <reg_0..3> token must never appear as an NTP or MTP target.
    for r_id in reg_ids:
        assert not np.any(batch.ntp_labels == r_id)
        assert not np.any(batch.mtp_labels == r_id)

    # <reg_3> must predict the next real token (unmasked NTP label).
    reg3_positions = np.where(batch.input_ids[0] == reg_ids[-1])[0]
    assert len(reg3_positions) >= 2
    for pos in reg3_positions:
        assert batch.ntp_labels[0, pos] != IGNORE_INDEX


def test_prefix_lm_collator_zero_leakage_mask_and_suffix_only_losses() -> None:
    seq_len = 64
    reg_ids = (3, 4, 5, 6)
    raw = np.arange(200, 200 + seq_len + 1, dtype=np.int64)
    collator = DevelopmentalCollator(seq_len=seq_len, reg_ids=reg_ids, mtp_k=4, seed=11)

    batch = collator.collate_batch([raw], force_mode="prefix_lm")
    assert batch.mode == "prefix_lm"
    assert batch.prefix_len is not None
    p = batch.prefix_len
    mask = batch.attention_allow_mask
    assert mask is not None and mask.shape == (seq_len, seq_len)

    # 0..P-1 is fully bidirectional; P..T-1 is strictly causal; prefix never sees >= P.
    assert np.all(mask[:p, :p])
    assert not np.any(mask[:p, p:])
    for row in range(p, seq_len):
        assert np.all(mask[row, : row + 1])
        assert not np.any(mask[row, row + 1 :])

    # <reg_0..3> sit exactly at P..P+3.
    assert tuple(batch.input_ids[0, p : p + 4].tolist()) == reg_ids

    # Zero NTP or MTP loss on bidirectional prefix or <reg_0..2>.
    first_pred_pos = p + 3
    assert np.all(batch.ntp_labels[0, :first_pred_pos] == IGNORE_INDEX)
    assert np.all(batch.mtp_labels[0, :, :first_pred_pos] == IGNORE_INDEX)
    # <reg_3> predicts the first causal suffix token.
    assert batch.ntp_labels[0, first_pred_pos] == raw[p]
    # Suffix MTP horizons predict strictly future suffix tokens (never prefix tokens).
    assert batch.mtp_labels[0, 0, first_pred_pos] == raw[p + 1]
    assert batch.mtp_labels[0, 1, first_pred_pos] == raw[p + 2]
    assert batch.mtp_labels[0, 2, first_pred_pos] == raw[p + 3]


def test_build_prefix_lm_allow_mask_validation() -> None:
    with pytest.raises(ValueError):
        build_prefix_lm_allow_mask(16, 0)
    with pytest.raises(ValueError):
        build_prefix_lm_allow_mask(16, 16)


def test_prepare_corpus_shards_end_to_end_filters_and_replays(tmp_path: Path) -> None:
    external = [
        "The cat sat by the warm fire. A fox is smaller than a bear.",
        "Little birds sang in the green meadow every morning.",
        "Children read storybooks and shared apples at lunch.",
    ] * 40
    word_corpus = [
        "bear is bigger than wolf .",
        "the spoken letter name aitch matches uppercase H and lowercase h .",
        "the spoken letter name double-u matches uppercase W and lowercase w .",
    ]
    manifest_path = prepare_corpus_shards(
        external_docs=external,
        word_corpus=word_corpus,
        out_dir=tmp_path,
        target_tokens=3_000,
        vocab_size=512,
        replay_ratio=0.05,
        val_ratio=0.10,
        seed=42,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["vocab_size"] == 512
    assert manifest["train_tokens"] > 0
    assert manifest["val_tokens"] > 0
    assert manifest["leakage_filter"]["dropped_combinatorial"] > 0
    assert (tmp_path / "tokenizer.json").exists()
