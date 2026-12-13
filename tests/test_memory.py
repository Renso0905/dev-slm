"""Tests for TokenIdEpisodicStore, 2-hop pools, M2 exact params, [NULL_MEM], and end-to-end M2 grads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from dev_slm.config import RECURSIVE_TIERS, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.memory import (
    TokenIdEpisodicStore,
    build_training_memory_batch,
    extract_index_terms,
    pack_chunk_episodes,
)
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
    return DevelopmentalTokenizer.train(_EP_CORPUS, vocab_size=512, min_frequency=2)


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

