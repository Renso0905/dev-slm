"""Tests for TokenIdEpisodicStore, 2-hop pools, M2 exact params, [NULL_MEM], and end-to-end M2 grads."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from dev_slm.config import RECURSIVE_TIERS, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.memory import (
    AsyncMemoryPrefetcher,
    TokenIdEpisodicStore,
    build_clean_episodic_store,
    build_memory_copy_batch,
    build_sleep_bridge_batch,
    build_training_memory_batch,
    extract_index_terms,
    pack_chunk_episodes,
    segment_text_to_episodes,
)
from dev_slm.memory.store import _extract_complete_shard_sentences
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import HybridMuonAdamW

_EP_CORPUS = [
    "park contains grove .",
    "grove contains tree .",
    "tree contains leaf .",
    "bear is bigger than wolf .",
    "wolf is bigger than fox .",
    ">> means the same as faster .",
    "!= means the same as opposite .",
    "⊃ means the same as contains .",
    "the spoken letter name double-u matches uppercase W and lowercase w .",
    "the spoken letter name aitch matches uppercase H and lowercase h .",
    "the cat sat on the warm mat near the sunny window .",
] * 10


@pytest.fixture(scope="module")
def ep_tokenizer() -> DevelopmentalTokenizer:
    return DevelopmentalTokenizer.train(_EP_CORPUS, vocab_size=540, min_frequency=2)


def test_extract_index_terms_preserves_symbols_and_hyphenated_compounds() -> None:
    terms = extract_index_terms(">> means the same as faster and double-u != ⊃ .")
    assert ">>" in terms
    assert "!=" in terms
    assert "⊃" in terms
    assert "double-u" in terms


def test_store_deduplication_symbol_retrieval_2hop_bridge_and_save_load(
    ep_tokenizer: DevelopmentalTokenizer, tmp_path: Path
) -> None:
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=16)
    # Ingest repeated corpus: canonical token-ID dedup keeps exactly 11 unique episodes!
    store.ingest_texts(_EP_CORPUS, ep_tokenizer)
    assert len(store) == 11

    # Relational symbol & hyphenated compound BM25 retrieval
    sym_hits = store.retrieve("SAMPLE: >>", top_k=2)
    assert any(">>" in store.get(eid).text for eid in sym_hits)

    double_u_hits = store.retrieve("Find the uppercase letter double-u.", top_k=2)
    assert any("double-u" in store.get(eid).text for eid in double_u_hits)

    # 2-hop bridge pool from 'park' must reach both 'park contains grove .' and 'grove contains tree .'
    pool = store.retrieve_two_hop_pool("SAMPLE: park", hop1_k=2, hop2_k=2)
    pool_texts = [store.get(eid).text for eid in pool]
    assert "park contains grove ." in pool_texts
    assert "grove contains tree ." in pool_texts

    # Sparse CSR batch retrieval matches symbol and 2-hop bridge retrieval.
    batch_pools = store.retrieve_two_hop_batch(["SAMPLE: >>", "SAMPLE: park"], hop1_k=2, hop2_k=2)
    assert any(">>" in store.get(eid).text for eid in batch_pools[0])
    batch_park_texts = [store.get(eid).text for eid in batch_pools[1]]
    assert "park contains grove ." in batch_park_texts
    assert "grove contains tree ." in batch_park_texts

    # Dense key + save/load round-trip
    store.set_dense_key(pool[0], np.ones(16, dtype=np.float32))
    store.save(tmp_path / "store")
    reloaded = TokenIdEpisodicStore.load(tmp_path / "store")
    assert len(reloaded) == len(store)
    assert reloaded.retrieve("SAMPLE: >>", top_k=1)


def test_store_novelty_idf_eviction_retains_high_surprise_facts() -> None:
    store = TokenIdEpisodicStore(max_episodes=3, key_dim=8)
    id_rare = store.add_episode("aitch matches uppercase H .", [10, 11, 12, 13], surprise=5.0)
    store.add_episode("cat cat cat cat .", [20, 20, 20, 20], surprise=0.1)
    store.add_episode("dog dog dog dog .", [30, 30, 30, 30], surprise=0.2)
    # Adding a 4th item must evict the low-surprise filler, never the high-surprise rare fact.
    store.add_episode("park contains grove .", [40, 41, 42, 43], surprise=3.0)
    assert len(store) == 3
    assert id_rare in store.all_episode_ids()


def test_store_pinned_non_eviction_self_exclusion_and_sleep_blacklist(
    ep_tokenizer: DevelopmentalTokenizer, tmp_path: Path
) -> None:
    store = TokenIdEpisodicStore(max_episodes=2, key_dim=8)
    id_pin = store.add_episode("otter carried lantern .", [10, 11, 12, 13], surprise=0.01, pinned=True)
    store.add_episode("badger built kettle .", [20, 21, 22, 23], surprise=5.0, pinned=False)
    # Overflowing max_episodes must evict the unpinned item, never the pinned item.
    store.add_episode("cobalt lantern glowed .", [30, 31, 32, 33], surprise=5.0, pinned=False)
    assert id_pin in store.all_episode_ids()
    assert store.get(id_pin).pinned is True

    # Save/load preserves pinned flag.
    store.save(tmp_path / "pinned_store")
    reloaded = TokenIdEpisodicStore.load(tmp_path / "pinned_store")
    assert any(reloaded.get(eid).pinned for eid in reloaded.all_episode_ids())

    # Exact self-window containment finds episodes without doc_id.
    contained = store.find_contained_episode_ids([99, 10, 11, 12, 13, 88])
    assert id_pin in contained

    # Sleep bridge sampler pairs clean non-benchmark episodes and strictly blacklists 53 held-out chain nodes.
    clean_store = TokenIdEpisodicStore(max_episodes=64, key_dim=8)
    clean_store.ingest_texts(
        [
            "otter carried lantern near meadow .",
            "lantern warmed cabin near meadow .",
            "badger polished kettle near harbor .",
            "kettle boiled water near harbor .",
            # Held-out chain episodes must NEVER be bridged in Sleep replay!
            "park contains grove .",
            "grove contains tree .",
        ],
        ep_tokenizer,
    )
    rng = random.Random(42)
    pairs = clean_store.sample_sleep_bridge_pairs(6, rng)
    assert len(pairs) >= 2
    for e1, e2, _ in pairs:
        txt = f"{clean_store.get(e1).text} {clean_store.get(e2).text}".lower()
        assert "park" not in txt and "grove" not in txt and "tree" not in txt

    sleep_out = build_sleep_bridge_batch(
        clean_store, ep_tokenizer, batch_size=2, rng=random.Random(7), chunk_size=32, k_mem=32
    )
    assert sleep_out is not None
    sleep_batch, sleep_mem = sleep_out
    assert sleep_batch.mode == "sleep_bridge"
    assert sleep_mem.target_pos_ep_idx is not None and sleep_mem.target_pos_ep_idx.shape == (2,)

    # Async prefetcher roundtrip.
    with AsyncMemoryPrefetcher(max_workers=1) as pref:
        pref.submit(lambda: 1234)
        assert pref.take() == 1234


def test_clean_segmentation_shard_trimming_and_bm25_floor(ep_tokenizer: DevelopmentalTokenizer) -> None:
    # 1. Word-boundary-safe long sentence splitting never chops through a multi-subword word.
    long_sent = "The firefighter carried lanterns and instruments through the meadow toward the sunny cabin."
    eps = segment_text_to_episodes(long_sent, ep_tokenizer, min_tokens=4, max_tokens=10, split_long_sentences=True)
    assert len(eps) >= 2
    for text, ids in eps:
        assert len(ids) <= 10
        first_tok = ep_tokenizer.id_to_token(ids[0])
        assert first_tok is not None and (first_tok.startswith("▁") or not first_tok[0].isalnum())
        assert text == text.strip()

    # 2. Shard window extraction drops partial leading/trailing fragments and splits across <eos>.
    win = (
        ep_tokenizer.encode("fragment ending here. The bear walked home.")
        + [ep_tokenizer.eos_id]
        + ep_tokenizer.encode("The otter built a raft. Incomplete tail")
    )
    clean_docs = _extract_complete_shard_sentences(win, ep_tokenizer)
    assert clean_docs == ["The bear walked home.", "The otter built a raft."]

    # 3. build_clean_episodic_store rejects incomplete/lowercase fragments for general docs.
    clean_store = build_clean_episodic_store(
        ["hythm broken start.", "Incomplete tail without period", "The bear watched the wolf."],
        ep_tokenizer,
        pinned_texts=["park contains grove ."],
        max_episodes=16,
    )
    texts = {clean_store.get(eid).text for eid in clean_store.all_episode_ids()}
    assert "park contains grove ." in texts
    assert "The bear watched the wolf." in texts
    assert "hythm broken start." not in texts
    assert "Incomplete tail without period" not in texts

    # 4. High min_bm25_score filters out weak hits cleanly on both sparse, single retrieve(), and hybrid dense paths.
    filtered = clean_store.retrieve_batch(["bear wolf"], top_k=2, min_bm25_score=999.0)
    assert filtered == [[]]
    assert clean_store.retrieve("bear wolf", top_k=2, min_bm25_score=999.0) == []
    assert clean_store.retrieve_two_hop_pool("bear wolf", hop1_k=2, hop2_k=2, min_bm25_score=999.0) == []
    for eid in clean_store.all_episode_ids():
        clean_store.set_dense_key(eid, np.ones((clean_store.key_dim,), dtype=np.float32))
    dq = np.ones((1, clean_store.key_dim), dtype=np.float32)
    assert clean_store.retrieve_batch(["bear wolf"], top_k=2, dense_queries=dq, min_bm25_score=999.0) == [[]]
    assert clean_store.retrieve("bear wolf", top_k=2, dense_query=dq[0], min_bm25_score=999.0) == []
    assert clean_store.retrieve_two_hop_batch(
        ["zzzznonexistenttermzzz"], hop1_k=2, hop2_k=2, dense_queries=dq, min_bm25_score=1.0
    ) == [[]]

    # 5. Long-sentence segmentation never splits between <caps> and its lowercase word token.
    caps_sent = "The park has GROVE and TREE and LEAF and WOLF and BEAR and FOX today."
    caps_eps = segment_text_to_episodes(caps_sent, ep_tokenizer, min_tokens=4, max_tokens=8, split_long_sentences=True)
    caps_id = ep_tokenizer.token_to_id("<caps>")
    assert caps_id is not None and len(caps_eps) >= 2
    for _, ids in caps_eps:
        assert ids[-1] != caps_id, "Never leave a dangling <caps> at the end of a split episode"


@pytest.mark.parametrize("tier", ["2M", "5M", "10M"])
def test_m2_exact_parameter_count_and_optimizer_partition(tier: str) -> None:
    cfg = RECURSIVE_TIERS[tier]
    assert cfg.use_episodic_memory is True
    model = RecursiveSLM(cfg)
    expected = estimate_recursive_params(cfg)
    assert sum(p.numel() for p in model.inference_parameters()) == expected["inference_total"]
    assert sum(p.numel() for p in model.parameters()) == expected["train_total"]

    optim = HybridMuonAdamW(model, lr=1e-3, weight_decay=0.1)
    assert sum(optim.param_counts.values()) == expected["train_total"]


def test_m2_end_to_end_gradients_and_null_mem_zero_gating(ep_tokenizer: DevelopmentalTokenizer) -> None:
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=32)
    store.ingest_texts(_EP_CORPUS[:11], ep_tokenizer)

    cfg = RecursiveSlmConfig(
        tier="tiny_m2",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=ep_tokenizer.vocab_size,
        max_seq_len=128,
        mem_chunk_size=16,
        mem_key_dim=32,
        use_episodic_memory=True,
    )
    model = RecursiveSLM(cfg).train()

    # Build a 2-chunk (32-token) input where chunk 0 mentions 'park' -> chunk 1 retrieves 'park contains grove .'
    p_ids = ep_tokenizer.encode("park contains grove . bear is bigger than wolf . the cat sat on the mat .")
    seq = (p_ids * 4)[:32]
    inp_np = np.asarray([seq], dtype=np.int64)
    mem_batch = build_training_memory_batch(inp_np, store, ep_tokenizer, chunk_size=16, k_mem=32)
    assert mem_batch is not None

    inp = torch.from_numpy(inp_np)
    ntp = torch.randint(0, ep_tokenizer.vocab_size, (1, 32))
    loss, _ = model.compute_loss(inp, ntp, None, num_loops=4, mem_batch=mem_batch, checkpoint_loops=True)
    assert torch.isfinite(loss)
    loss.backward()

    assert model.w_q_mem is not None and model.w_q_mem.weight.grad is not None
    assert model.w_q_mem.weight.grad.abs().sum() > 0
    assert model.w_k_mem is not None and model.w_k_mem.weight.grad is not None
    assert model.w_k_mem.weight.grad.abs().sum() > 0
    assert model.mem_seg_emb is not None and model.mem_seg_emb.grad is not None
    assert model.k_null is not None and model.k_null.grad is not None
    assert model.g_tau is not None and model.g_tau.grad is not None

    # Verify [NULL_MEM] zero-gating: when chunk has NO valid memory tokens (all False),
    # M2 output equals M2 output with mem_batch=None (exact identity since v_null == 0!).
    model.eval()
    empty_ep_batch = pack_chunk_episodes(store, [[[]]], chunk_size=16, k_mem=8, pad_id=ep_tokenizer.pad_id)
    assert empty_ep_batch is None

    # Force all chunk_tok_valid=False on an existing mem_batch -> softmax puts 100% weight on [NULL_MEM] (v=0).
    masked_batch = build_training_memory_batch(inp_np, store, ep_tokenizer, chunk_size=16, k_mem=32)
    assert masked_batch is not None
    zero_valid = type(masked_batch)(
        unique_ep_ids=masked_batch.unique_ep_ids,
        unique_ep_mask=masked_batch.unique_ep_mask,
        chunk_tok_flat_idx=masked_batch.chunk_tok_flat_idx,
        chunk_tok_ep_idx=masked_batch.chunk_tok_ep_idx,
        chunk_tok_valid=torch.zeros_like(masked_batch.chunk_tok_valid),
        chunk_size=masked_batch.chunk_size,
    )
    with torch.no_grad():
        logits_no_mem, _, _ = model.forward_logits(inp, num_loops=3, mem_batch=None)
        logits_null_only, _, _ = model.forward_logits(inp, num_loops=3, mem_batch=zero_valid)
        assert torch.allclose(logits_no_mem, logits_null_only, atol=1e-5)


@pytest.mark.gpu
def test_gpu_m2_2m_full_bptt_with_live_episodic_memory(ep_tokenizer: DevelopmentalTokenizer) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    device = torch.device("cuda")
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=128)
    store.ingest_texts(_EP_CORPUS[:11], ep_tokenizer)

    model = RecursiveSLM(RECURSIVE_TIERS["2M"]).to(device).train()
    eids = store.all_episode_ids()[:4]
    # Build a synthetic [B=8, n_chunks=16] packed episodic batch for T=1024, C=64, K_mem=64.
    chunk_eps = [[eids for _ in range(16)] for _ in range(8)]
    mem_batch = pack_chunk_episodes(store, chunk_eps, chunk_size=64, k_mem=64, pad_id=ep_tokenizer.pad_id)
    assert mem_batch is not None
    mem_batch = mem_batch.to(device)

    inp = torch.randint(0, 4096, (8, 1024), device=device)
    ntp = torch.randint(0, 4096, (8, 1024), device=device)
    mtp = torch.randint(0, 4096, (8, 3, 1024), device=device)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.compute_loss(inp, ntp, mtp, num_loops=8, mem_batch=mem_batch, checkpoint_loops=True)
    assert torch.isfinite(loss)
    loss.backward()

    assert model.w_q_mem is not None and model.w_q_mem.weight.grad is not None
    assert model.w_q_mem.weight.grad.abs().sum() > 0
    assert model.w_k_mem is not None and model.w_k_mem.weight.grad is not None
    assert model.w_k_mem.weight.grad.abs().sum() > 0
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    assert peak_gb < 2.5, f"M2-2M R=8 B=8 episodic peak VRAM too high: {peak_gb:.2f} GB"


def test_episodic_memory_canon_pad_zero_masking_prevents_contamination(
    ep_tokenizer: DevelopmentalTokenizer,
) -> None:
    from dev_slm.memory.batcher import EpisodicMemoryBatch

    store = TokenIdEpisodicStore(max_episodes=64, key_dim=16)
    store.ingest_texts(
        [
            "park contains grove .",
            "the cat sat on the warm mat near the sunny window .",
        ],
        ep_tokenizer,
    )
    eids = store.all_episode_ids()

    cfg = RecursiveSlmConfig(
        tier="tiny_m3_canon",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=ep_tokenizer.vocab_size,
        max_seq_len=128,
        mem_chunk_size=16,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_gated_attention=True,
        use_canon_layers=True,
        canon_kernel_size=4,
        use_loop_attn_res=True,
        loop_attn_res_window=4,
    )
    model = RecursiveSLM(cfg).eval()

    # Encode episode 0 alone (unpadded) vs padded with random non-pad noise tokens in mask=False positions.
    short_batch = pack_chunk_episodes(store, [[[eids[0]]]], chunk_size=16, k_mem=16, pad_id=ep_tokenizer.pad_id)
    assert short_batch is not None
    short_len = short_batch.unique_ep_ids.shape[1]

    # Build a padded batch where leading and trailing positions are mask=False filled with arbitrary noisy token IDs.
    lead_pad = 3
    trail_pad = 4
    noisy_ids = torch.randint(7, ep_tokenizer.vocab_size, (1, lead_pad + short_len + trail_pad), dtype=torch.long)
    noisy_ids[:, lead_pad : lead_pad + short_len] = short_batch.unique_ep_ids
    noisy_mask = torch.zeros_like(noisy_ids, dtype=torch.bool)
    noisy_mask[:, lead_pad : lead_pad + short_len] = True
    noisy_batch = EpisodicMemoryBatch(
        unique_ep_ids=noisy_ids,
        unique_ep_mask=noisy_mask,
        chunk_tok_flat_idx=short_batch.chunk_tok_flat_idx + lead_pad,
        chunk_tok_ep_idx=short_batch.chunk_tok_ep_idx,
        chunk_tok_valid=short_batch.chunk_tok_valid,
        chunk_size=16,
    )

    with torch.no_grad():
        enc_clean = model.encode_episodic_memory(short_batch)
        enc_noisy = model.encode_episodic_memory(noisy_batch)
        assert torch.allclose(enc_clean.k_ep_live, enc_noisy.k_ep_live, atol=1e-5)
        assert torch.allclose(enc_clean.k_mem_core, enc_noisy.k_mem_core, atol=1e-5)
        assert torch.allclose(enc_clean.v_mem_core, enc_noisy.v_mem_core, atol=1e-5)

        # Also verify [NULL_MEM] zero-gating and end-to-end forward with all 3 Tier-1 features active.
        inp = torch.randint(0, ep_tokenizer.vocab_size, (1, 16))
        zero_valid = EpisodicMemoryBatch(
            unique_ep_ids=noisy_batch.unique_ep_ids,
            unique_ep_mask=noisy_batch.unique_ep_mask,
            chunk_tok_flat_idx=noisy_batch.chunk_tok_flat_idx,
            chunk_tok_ep_idx=noisy_batch.chunk_tok_ep_idx,
            chunk_tok_valid=torch.zeros_like(noisy_batch.chunk_tok_valid),
            chunk_size=16,
        )
        logits_no_mem, _, _ = model.forward_logits(inp, num_loops=5, mem_batch=None)
        logits_null, _, _ = model.forward_logits(inp, num_loops=5, mem_batch=zero_valid)
        assert torch.allclose(logits_no_mem, logits_null, atol=1e-5)


@pytest.mark.gpu
def test_gpu_memory_copy_batch_autocast_efficient_attention(ep_tokenizer: DevelopmentalTokenizer) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    device = torch.device("cuda")
    batch, mem_batch = build_memory_copy_batch(
        ep_tokenizer,
        batch_size=4,
        rng=random.Random(7),
        reg_ids=ep_tokenizer.reg_ids,
        mtp_k=4,
        chunk_size=128,
        k_mem=64,
    )
    cfg = RecursiveSlmConfig(
        tier="tiny_m3_mc_gpu",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=ep_tokenizer.vocab_size,
        max_seq_len=256,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        use_gated_attention=True,
        use_canon_layers=True,
        use_loop_attn_res=True,
    )
    model = RecursiveSLM(cfg).to(device).train()
    assert batch.attention_allow_mask is not None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.compute_loss(
            torch.from_numpy(batch.input_ids).to(device),
            torch.from_numpy(batch.ntp_labels).to(device),
            torch.from_numpy(batch.mtp_labels).to(device),
            num_loops=4,
            attention_allow_mask=torch.from_numpy(batch.attention_allow_mask).to(device),
            mem_batch=mem_batch.to(device),
            prefix_len=batch.prefix_len,
            infonce_weight=0.1,
            checkpoint_loops=True,
        )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.null_mem_bias is not None and model.null_mem_bias.grad is not None



def test_memory_copy_and_distractor_rejection_batch_grads_and_zero_leakage(
    ep_tokenizer: DevelopmentalTokenizer,
) -> None:
    from dev_slm.data.leakage_filter import ZeroLeakageParaphraseFilter

    batch, mem_batch = build_memory_copy_batch(
        ep_tokenizer,
        batch_size=8,
        rng=random.Random(123),
        reg_ids=ep_tokenizer.reg_ids,
        mtp_k=4,
        chunk_size=128,
        k_mem=64,
    )
    assert batch.mode == "mem_copy"
    assert batch.prefix_len is not None
    assert batch.attention_allow_mask is not None
    assert batch.attention_allow_mask.ndim == 3
    assert mem_batch.target_pos_ep_idx is not None
    targets = mem_batch.target_pos_ep_idx.tolist()
    assert any(t >= 0 for t in targets), "Expected positive copy rows in mem_copy batch"
    assert any(t == -1 for t in targets), "Expected negative distractor-rejection rows in mem_copy batch"

    # Zero leakage check on every episode inside the batch.
    filt = ZeroLeakageParaphraseFilter()
    for row in mem_batch.unique_ep_ids.tolist():
        clean_ids = [tid for tid in row if tid != ep_tokenizer.pad_id]
        if clean_ids:
            assert filt.is_safe_document(ep_tokenizer.decode(clean_ids, skip_special_tokens=True))

    # End-to-end forward + backward with InfoNCE + [NULL_MEM] bias gradients.
    cfg = RecursiveSlmConfig(
        tier="tiny_m3_mc",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=ep_tokenizer.vocab_size,
        max_seq_len=256,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        use_gated_attention=True,
        use_canon_layers=True,
        use_loop_attn_res=True,
    )
    model = RecursiveSLM(cfg).train()
    loss, metrics = model.compute_loss(
        torch.from_numpy(batch.input_ids),
        torch.from_numpy(batch.ntp_labels),
        torch.from_numpy(batch.mtp_labels),
        num_loops=4,
        attention_allow_mask=torch.from_numpy(batch.attention_allow_mask),
        mem_batch=mem_batch,
        prefix_len=batch.prefix_len,
        infonce_weight=0.1,
        checkpoint_loops=True,
    )
    assert torch.isfinite(loss)
    assert "infonce_loss" in metrics
    assert "infonce_pre_loss" in metrics
    loss.backward()
    assert model.null_mem_bias is not None and model.null_mem_bias.grad is not None
    assert model.null_mem_bias.grad.abs().item() > 0.0
    assert model.w_q_mem is not None and model.w_q_mem.weight.grad is not None
    assert model.w_q_mem.weight.grad.abs().sum() > 0.0
    assert model.w_k_mem is not None and model.w_k_mem.weight.grad is not None
    assert model.w_k_mem.weight.grad.abs().sum() > 0.0


def test_memory_copy_row_diversity_includes_structured_positive_and_non_passage_negatives() -> None:
    from dev_slm.data.leakage_filter import ZeroLeakageParaphraseFilter
    from dev_slm.memory.batcher import _get_qa_pools, _sample_mem_copy_row

    pools = _get_qa_pools()
    filt = ZeroLeakageParaphraseFilter()
    rng = random.Random(77)

    neg_prompts: list[str] = []
    for _ in range(40):
        pr, ans, dists, tgt = _sample_mem_copy_row(pools, rng, is_positive=False, n_distractors=3)
        assert tgt is None
        assert ans.strip()
        assert filt.is_safe_document(pr)
        for d in dists:
            assert filt.is_safe_document(d)
        neg_prompts.append(pr)
    assert any(p.startswith("Passage:") for p in neg_prompts)
    assert any(p.startswith("Question:") for p in neg_prompts), "Expected Question-only negative rows"
    assert any(not p.startswith(("Passage:", "Question:")) for p in neg_prompts), "Expected plain-prose negative rows"

    pos_prompts: list[str] = []
    for _ in range(40):
        pr, ans, facts, tgt = _sample_mem_copy_row(pools, rng, is_positive=True, n_distractors=3)
        assert tgt is not None and tgt in facts
        assert ans.strip()
        assert filt.is_safe_document(pr)
        for f in facts:
            assert filt.is_safe_document(f)
        pos_prompts.append(pr)
    assert any("ARRAY:" in p and "ANSWER:" in p for p in pos_prompts), "Expected structured choice-lookup positive rows"
    assert any("Question:" in p for p in pos_prompts), "Expected plain-English Question positive rows"


def test_window_bytes_self_exclusion_matches_exact_contained_ids_and_multiworker_prefetch() -> None:
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=8)
    e0 = store.add_episode("alpha beta gamma delta", [10, 11, 12, 13], surprise=5.0)
    e1 = store.add_episode("alpha beta gamma omega", [10, 11, 12, 99], surprise=4.0)
    e2 = store.add_episode("alpha beta zebra yak", [10, 11, 20, 21], surprise=3.0)
    e3 = store.add_episode("omega quartz basalt", [99, 30, 31, 32], surprise=2.0)

    win = [5, 10, 11, 12, 13, 88, 99, 30, 31, 32, 7]
    win_bytes = np.ascontiguousarray(win, dtype=np.uint32).tobytes()

    contained = store.find_contained_episode_ids(win)
    assert contained == {e0, e3}
    assert store._is_episode_contained_in_u32_bytes(e0, win_bytes)
    assert store._is_episode_contained_in_u32_bytes(e3, win_bytes)
    assert not store._is_episode_contained_in_u32_bytes(e1, win_bytes)
    assert not store._is_episode_contained_in_u32_bytes(e2, win_bytes)

    res_ids = store.retrieve_two_hop_batch(
        ["alpha beta gamma"],
        hop1_k=2,
        hop2_k=2,
        exclude_episode_ids_per_query=[contained],
    )
    res_win = store.retrieve_two_hop_batch(
        ["alpha beta gamma"],
        hop1_k=2,
        hop2_k=2,
        exclude_windows_per_query=[win_bytes],
    )
    assert res_win == res_ids
    assert e0 not in res_win[0] and e3 not in res_win[0]
    assert e1 in res_win[0]

    with AsyncMemoryPrefetcher(max_workers=2) as pref:
        pref.submit(lambda: "first")
        pref.submit(lambda: "second")
        assert pref.pending_count == 2
        assert pref.take() == "first"
        assert pref.take() == "second"
        assert not pref.has_pending


