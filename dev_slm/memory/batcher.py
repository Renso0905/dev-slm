"""Zero-leakage chunked 2-hop candidate pool builder & microbatch episode deduplicator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dev_slm.memory.store import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer


@dataclass(frozen=True)
class EpisodicMemoryBatch:
    """Deduplicated episode tokens + packed chunk gather indices for M2 Core cross-attention.

    Shapes:
    - unique_ep_ids: [U, L_ep] int64 padded episode token IDs (re-encoded ONCE via bidir Prelude)
    - unique_ep_mask: [U, L_ep] bool valid-token mask
    - chunk_tok_flat_idx: [B, n_chunks, K_mem] int64 index into flattened [U * L_ep] states
    - chunk_tok_ep_idx: [B, n_chunks, K_mem] int64 index into [0..U-1] for episode k_ep_live bias
    - chunk_tok_valid: [B, n_chunks, K_mem] bool valid-slot mask (False -> -inf logit bias)
    """

    unique_ep_ids: torch.Tensor
    unique_ep_mask: torch.Tensor
    chunk_tok_flat_idx: torch.Tensor
    chunk_tok_ep_idx: torch.Tensor
    chunk_tok_valid: torch.Tensor
    chunk_size: int

    def to(self, device: torch.device | str) -> EpisodicMemoryBatch:
        return EpisodicMemoryBatch(
            unique_ep_ids=self.unique_ep_ids.to(device, non_blocking=True),
            unique_ep_mask=self.unique_ep_mask.to(device, non_blocking=True),
            chunk_tok_flat_idx=self.chunk_tok_flat_idx.to(device, non_blocking=True),
            chunk_tok_ep_idx=self.chunk_tok_ep_idx.to(device, non_blocking=True),
            chunk_tok_valid=self.chunk_tok_valid.to(device, non_blocking=True),
            chunk_size=self.chunk_size,
        )


def pack_chunk_episodes(
    store: TokenIdEpisodicStore,
    chunk_episode_ids: list[list[list[int]]],
    *,
    chunk_size: int = 64,
    k_mem: int = 96,
    pad_id: int = 2,
) -> EpisodicMemoryBatch | None:
    """Deduplicate unique episodes across [B, n_chunks] and pack tokens into <= k_mem slots/chunk."""
    bsz = len(chunk_episode_ids)
    n_chunks = len(chunk_episode_ids[0]) if bsz > 0 else 0

    unique_ids: list[int] = []
    ep_to_u: dict[int, int] = {}
    for b in range(bsz):
        for c in range(n_chunks):
            for eid in chunk_episode_ids[b][c]:
                if eid not in ep_to_u:
                    ep_to_u[eid] = len(unique_ids)
                    unique_ids.append(eid)

    if not unique_ids:
        return None

    u_count = len(unique_ids)
    max_ep_len = max(len(store.get(eid).token_ids) for eid in unique_ids)

    u_ids = np.full((u_count, max_ep_len), pad_id, dtype=np.int64)
    u_mask = np.zeros((u_count, max_ep_len), dtype=bool)
    for u_idx, eid in enumerate(unique_ids):
        toks = store.get(eid).token_ids
        u_ids[u_idx, : len(toks)] = toks
        u_mask[u_idx, : len(toks)] = True

    tok_flat_idx = np.zeros((bsz, n_chunks, k_mem), dtype=np.int64)
    tok_ep_idx = np.zeros((bsz, n_chunks, k_mem), dtype=np.int64)
    tok_valid = np.zeros((bsz, n_chunks, k_mem), dtype=bool)

    for b in range(bsz):
        for c in range(n_chunks):
            cursor = 0
            for eid in chunk_episode_ids[b][c]:
                u_idx = ep_to_u[eid]
                ep_len = len(store.get(eid).token_ids)
                take = min(ep_len, k_mem - cursor)
                if take <= 0:
                    break
                base = u_idx * max_ep_len
                tok_flat_idx[b, c, cursor : cursor + take] = np.arange(base, base + take, dtype=np.int64)
                tok_ep_idx[b, c, cursor : cursor + take] = u_idx
                tok_valid[b, c, cursor : cursor + take] = True
                cursor += take

    return EpisodicMemoryBatch(
        unique_ep_ids=torch.from_numpy(u_ids),
        unique_ep_mask=torch.from_numpy(u_mask),
        chunk_tok_flat_idx=torch.from_numpy(tok_flat_idx),
        chunk_tok_ep_idx=torch.from_numpy(tok_ep_idx),
        chunk_tok_valid=torch.from_numpy(tok_valid),
        chunk_size=chunk_size,
    )


def build_training_memory_batch(
    input_ids: np.ndarray,
    store: TokenIdEpisodicStore,
    tokenizer: DevelopmentalTokenizer,
    *,
    chunk_size: int = 64,
    k_mem: int = 96,
    prefix_len: int | None = None,
    bm25_weight: float = 0.7,
    hop1_k: int = 4,
    hop2_k: int = 4,
) -> EpisodicMemoryBatch | None:
    """Build zero-leakage chunked 2-hop memory pools for a [B, T] Causal NTP or Prefix-LM batch.

    Causality guarantees:
    - Causal NTP: chunk c queries strictly from prefix tokens `< c * C` (chunk 0 receives empty pool).
    - Prefix-LM: chunks overlapping `0..P+3` query strictly from the trailing prompt window
      `max(0, P - 48):P` so 5-shot examples never drown out the active test episode; suffix chunks
      `> P` query causally from `< c * C`.
    """
    bsz, seq_len = input_ids.shape
    n_chunks = (seq_len + chunk_size - 1) // chunk_size
    chunk_ep_ids: list[list[list[int]]] = [[[] for _ in range(n_chunks)] for _ in range(bsz)]

    # Collect all non-empty chunk/prefix queries once, then run ONE vectorized sparse 2-hop batch!
    unique_queries: list[str] = []
    # Map each (b, c) to index into unique_queries (-1 means empty / chunk 0 causal NTP).
    query_slot_map: list[list[int]] = [[-1 for _ in range(n_chunks)] for _ in range(bsz)]

    for b in range(bsz):
        seq = input_ids[b].tolist()
        prefix_q_idx = -1
        if prefix_len is not None and prefix_len > 0:
            tail_start = max(0, prefix_len - 48)
            q_text = tokenizer.decode(seq[tail_start:prefix_len], skip_special_tokens=True)
            prefix_q_idx = len(unique_queries)
            unique_queries.append(q_text)

        for c in range(n_chunks):
            c_start = c * chunk_size
            if prefix_q_idx >= 0 and c_start < (prefix_len or 0) + 4:
                query_slot_map[b][c] = prefix_q_idx
                continue
            if c == 0:
                continue
            win_start = max(0, c_start - chunk_size)
            q_text = tokenizer.decode(seq[win_start:c_start], skip_special_tokens=True)
            query_slot_map[b][c] = len(unique_queries)
            unique_queries.append(q_text)

    if unique_queries:
        retrieved = store.retrieve_two_hop_batch(unique_queries, hop1_k=hop1_k, hop2_k=hop2_k)
        for b in range(bsz):
            for c in range(n_chunks):
                q_idx = query_slot_map[b][c]
                if q_idx >= 0:
                    chunk_ep_ids[b][c] = retrieved[q_idx]

    return pack_chunk_episodes(store, chunk_ep_ids, chunk_size=chunk_size, k_mem=k_mem, pad_id=tokenizer.pad_id)
