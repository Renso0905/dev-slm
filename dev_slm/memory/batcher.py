"""Zero-leakage chunked 2-hop candidate pool builder, Sleep bridge batcher, and async prefetcher."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import torch

from dev_slm.data.collator import IGNORE_INDEX, CollatedBatch, build_prefix_lm_allow_mask
from dev_slm.data.procedural_qa import PlainEnglishQAConfig, PlainEnglishQAGenerator
from dev_slm.memory.store import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer

_T = TypeVar("_T")


@dataclass(frozen=True)
class EpisodicMemoryBatch:
    """Deduplicated episode tokens + packed chunk gather indices for M2/M3 Core cross-attention.

    Shapes:
    - unique_ep_ids: [U, L_ep] int64 padded episode token IDs (re-encoded ONCE via bidir Prelude)
    - unique_ep_mask: [U, L_ep] bool valid-token mask
    - chunk_tok_flat_idx: [B, n_chunks, K_mem] int64 index into flattened [U * L_ep] states
    - chunk_tok_ep_idx: [B, n_chunks, K_mem] int64 index into [0..U-1] for episode k_ep_live bias
    - chunk_tok_valid: [B, n_chunks, K_mem] bool valid-slot mask (False -> -inf logit bias)
    - target_pos_ep_idx: optional [B] int64 target positive episode index in [0..U-1] (for Sleep InfoNCE)
    """

    unique_ep_ids: torch.Tensor
    unique_ep_mask: torch.Tensor
    chunk_tok_flat_idx: torch.Tensor
    chunk_tok_ep_idx: torch.Tensor
    chunk_tok_valid: torch.Tensor
    chunk_size: int
    target_pos_ep_idx: torch.Tensor | None = None
    # [B, chunks, slots, 4]: kind (0 episode, 1 passage, 2 journal), record, offset, version.
    # Negative values denote hidden or untraceable slots. Only source records may be packed.
    origins: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> EpisodicMemoryBatch:
        return EpisodicMemoryBatch(
            unique_ep_ids=self.unique_ep_ids.to(device, non_blocking=True),
            unique_ep_mask=self.unique_ep_mask.to(device, non_blocking=True),
            chunk_tok_flat_idx=self.chunk_tok_flat_idx.to(device, non_blocking=True),
            chunk_tok_ep_idx=self.chunk_tok_ep_idx.to(device, non_blocking=True),
            chunk_tok_valid=self.chunk_tok_valid.to(device, non_blocking=True),
            chunk_size=self.chunk_size,
            origins=self.origins.to(device, non_blocking=True) if self.origins is not None else None,
            target_pos_ep_idx=(
                self.target_pos_ep_idx.to(device, non_blocking=True)
                if self.target_pos_ep_idx is not None
                else None
            ),
        )


def pack_chunk_episodes(
    store: TokenIdEpisodicStore,
    chunk_episode_ids: list[list[list[int]]],
    *,
    chunk_size: int = 64,
    k_mem: int = 96,
    pad_id: int = 2,
    target_episode_ids: list[int] | None = None,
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
    origins = np.full((bsz, n_chunks, k_mem, 4), -1, dtype=np.int64)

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
                origins[b, c, cursor : cursor + take] = (0, eid, 0, 0)
                origins[b, c, cursor : cursor + take, 2] = np.arange(take)
                cursor += take

    target_pos_t: torch.Tensor | None = None
    if target_episode_ids is not None:
        pos_arr = np.asarray([ep_to_u.get(eid, -1) for eid in target_episode_ids], dtype=np.int64)
        target_pos_t = torch.from_numpy(pos_arr)

    return EpisodicMemoryBatch(
        unique_ep_ids=torch.from_numpy(u_ids),
        unique_ep_mask=torch.from_numpy(u_mask),
        chunk_tok_flat_idx=torch.from_numpy(tok_flat_idx),
        chunk_tok_ep_idx=torch.from_numpy(tok_ep_idx),
        chunk_tok_valid=torch.from_numpy(tok_valid),
        origins=torch.from_numpy(origins),
        chunk_size=chunk_size,
        target_pos_ep_idx=target_pos_t,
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
    dense_queries: np.ndarray | None = None,
    exclude_self_window: bool = True,
    max_query_terms: int | None = 12,
    min_bm25_idf_mult: float = 1.45,
) -> EpisodicMemoryBatch | None:
    """Build zero-leakage chunked 2-hop memory pools for a [B, T] Causal NTP or Prefix-LM batch.

    Causality & anti-shortcut guarantees:
    - Causal NTP: chunk c queries strictly from prefix tokens `< c * C` (chunk 0 receives empty pool).
    - Prefix-LM: chunks overlapping `0..P+3` query strictly from the trailing prompt window
      `max(0, P - 48):P`; suffix chunks `> P` query causally from `< c * C`.
    - When `exclude_self_window=True`, any store episode whose exact token sequence occurs verbatim
      inside row `b`'s local window `input_ids[b]` is strictly excluded so `[MEM]` cannot collapse
      into a trivial copy shortcut even when `doc_id` metadata is absent.
    """
    bsz, seq_len = input_ids.shape
    n_chunks = (seq_len + chunk_size - 1) // chunk_size
    chunk_ep_ids: list[list[list[int]]] = [[[] for _ in range(n_chunks)] for _ in range(bsz)]

    unique_queries: list[str] = []
    query_win_bytes: list[bytes | None] = []
    query_slot_map: list[list[int]] = [[-1 for _ in range(n_chunks)] for _ in range(bsz)]

    for b in range(bsz):
        seq = input_ids[b].tolist()
        win_b = np.ascontiguousarray(input_ids[b], dtype=np.uint32).tobytes() if exclude_self_window else None

        prefix_q_idx = -1
        if prefix_len is not None and prefix_len > 0:
            tail_start = max(0, prefix_len - 48)
            q_text = tokenizer.decode(seq[tail_start:prefix_len], skip_special_tokens=True)
            prefix_q_idx = len(unique_queries)
            unique_queries.append(q_text)
            query_win_bytes.append(win_b)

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
            query_win_bytes.append(win_b)

    if unique_queries:
        eff_dense: np.ndarray | None = dense_queries
        if dense_queries is not None and dense_queries.shape[0] == bsz and len(unique_queries) != bsz:
            # Broadcast [B, D_key] per-row dense queries to each query slot belonging to row b.
            q_to_row = [0] * len(unique_queries)
            for b in range(bsz):
                for c in range(n_chunks):
                    q_idx = query_slot_map[b][c]
                    if q_idx >= 0:
                        q_to_row[q_idx] = b
            eff_dense = dense_queries[np.asarray(q_to_row, dtype=np.int64)]

        # Apply a scale-aware BM25 relevance floor on large stores (>=1k eps) so noisy weak hits
        # cleanly return [] and [NULL_MEM] stays calibrated rather than suppressing all memory.
        min_bm25 = (
            float(min_bm25_idf_mult) * math.log(max(2, len(store)))
            if len(store) >= 1_000 and min_bm25_idf_mult > 0.0
            else 0.0
        )
        retrieved = store.retrieve_two_hop_batch(
            unique_queries,
            hop1_k=hop1_k,
            hop2_k=hop2_k,
            dense_queries=eff_dense,
            bm25_weight=bm25_weight,
            exclude_windows_per_query=query_win_bytes if exclude_self_window else None,
            max_query_terms=max_query_terms,
            min_bm25_score=min_bm25,
        )
        for b in range(bsz):
            for c in range(n_chunks):
                q_idx = query_slot_map[b][c]
                if q_idx >= 0:
                    chunk_ep_ids[b][c] = retrieved[q_idx]

    return pack_chunk_episodes(store, chunk_ep_ids, chunk_size=chunk_size, k_mem=k_mem, pad_id=tokenizer.pad_id)


def build_sleep_bridge_batch(
    store: TokenIdEpisodicStore,
    tokenizer: DevelopmentalTokenizer,
    *,
    batch_size: int,
    rng: random.Random,
    reg_ids: tuple[int, ...] = (3, 4, 5, 6),
    mtp_k: int = 4,
    chunk_size: int = 128,
    k_mem: int = 64,
    n_negatives: int = 5,
    max_sleep_seq_len: int = 128,
) -> tuple[CollatedBatch, EpisodicMemoryBatch] | None:
    """Build a zero-leakage Sleep consolidation batch pairing safe 2-hop store episodes `(e1, e2)`.

    Layout per row `b` (Prefix-LM over compact `sleep_seq_len <= max_sleep_seq_len`):
      - Bidirectional prefix `[0..P-1]`: `e1` tokens (left-padded with `pad_id` to shared `P`).
      - Registers `[P..P+3]`: `<reg_0..3>`.
      - Causal suffix `[P+4..]`: `e2` tokens + `<eos>` (supervised strictly on `e2 + <eos>`).
      - `[MEM]` pool for row `b`: contains `e2` (absent from prefix!) + `n_negatives` unrelated
        store distractors, and records `target_pos_ep_idx[b]` for InfoNCE key alignment!
    """
    pairs = store.sample_sleep_bridge_pairs(batch_size, rng)
    if len(pairs) < max(2, batch_size // 2):
        return None
    while len(pairs) < batch_size:
        pairs.append(pairs[len(pairs) % len(pairs)])
    pairs = pairs[:batch_size]

    k_reg = len(reg_ids)
    n_aux = max(0, mtp_k - 1)
    pad_id = tokenizer.pad_id
    eos_id = tokenizer.eos_id

    max_e1 = max(len(store.get(e1).token_ids) for e1, _, _ in pairs)
    max_e2 = max(len(store.get(e2).token_ids) + 1 for _, e2, _ in pairs)  # +1 for <eos>
    prefix_len = max(8, min(max_e1, max_sleep_seq_len // 2))
    t_len = min(max_sleep_seq_len, max(32, prefix_len + k_reg + max_e2 + 2))
    # Guarantee prefix_len < t_len - k_reg - 2 so suffix has supervised tokens.
    prefix_len = min(prefix_len, t_len - k_reg - 4)
    if prefix_len < 4:
        return None

    suffix_start = prefix_len + k_reg
    max_sup_len = (t_len + 1) - suffix_start

    input_ids = np.full((batch_size, t_len), pad_id, dtype=np.int64)
    ntp_labels = np.full((batch_size, t_len), IGNORE_INDEX, dtype=np.int64)
    mtp_labels = np.full((batch_size, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)

    all_ids = store.all_episode_ids()
    n_chunks = (t_len + chunk_size - 1) // chunk_size
    chunk_ep_ids: list[list[list[int]]] = [[[] for _ in range(n_chunks)] for _ in range(batch_size)]
    target_eids: list[int] = []

    for b, (e1_id, e2_id, _) in enumerate(pairs):
        e1_toks = list(store.get(e1_id).token_ids)[-prefix_len:]
        e2_toks = [*list(store.get(e2_id).token_ids), eos_id][:max_sup_len]
        sup_len = len(e2_toks)

        # Right-align e1 inside bidirectional prefix so <reg_0> immediately follows e1.
        seq = np.full((t_len + 1,), pad_id, dtype=np.int64)
        seq[prefix_len - len(e1_toks) : prefix_len] = e1_toks
        seq[prefix_len:suffix_start] = reg_ids
        seq[suffix_start : suffix_start + sup_len] = e2_toks

        input_ids[b] = seq[:t_len]
        first_pred_pos = suffix_start - 1
        ntp_labels[b, first_pred_pos : first_pred_pos + sup_len] = seq[
            first_pred_pos + 1 : first_pred_pos + 1 + sup_len
        ]
        for h_idx in range(n_aux):
            horizon = h_idx + 2
            end_pos = min(t_len + 1 - horizon, first_pred_pos + sup_len - (horizon - 1))
            if end_pos > first_pred_pos:
                mtp_labels[b, h_idx, first_pred_pos:end_pos] = seq[
                    first_pred_pos + horizon : end_pos + horizon
                ]

        # Build [MEM] candidate pool containing e2 (positive) + O(k) random negatives (excluding e1).
        pool = [e2_id]
        if len(all_ids) > 2 and n_negatives > 0:
            picked: set[int] = {e1_id, e2_id}
            attempts = 0
            while len(pool) < 1 + n_negatives and attempts < n_negatives * 8:
                cand = all_ids[rng.randrange(len(all_ids))]
                attempts += 1
                if cand not in picked:
                    picked.add(cand)
                    pool.append(cand)
        rng.shuffle(pool)
        for c in range(n_chunks):
            chunk_ep_ids[b][c] = list(pool)
        target_eids.append(e2_id)

    allow_mask = build_prefix_lm_allow_mask(t_len, prefix_len)
    collated = CollatedBatch(
        mode="sleep_bridge",
        input_ids=input_ids,
        ntp_labels=ntp_labels,
        mtp_labels=mtp_labels,
        prefix_len=prefix_len,
        attention_allow_mask=allow_mask,
    )
    mem_batch = pack_chunk_episodes(
        store,
        chunk_ep_ids,
        chunk_size=chunk_size,
        k_mem=k_mem,
        pad_id=pad_id,
        target_episode_ids=target_eids,
    )
    if mem_batch is None:
        return None
    return collated, mem_batch


_MEM_COPY_MONTHS: tuple[str, ...] = (
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MEM_COPY_DAYS: tuple[str, ...] = ("Friday", "Saturday", "Sunday")
_QA_GEN_CACHE: dict[frozenset[str] | None, PlainEnglishQAGenerator] = {}


def _get_qa_pools(banned_words: frozenset[str] | None = None) -> PlainEnglishQAGenerator:
    gen = _QA_GEN_CACHE.get(banned_words)
    if gen is None:
        gen = PlainEnglishQAGenerator(PlainEnglishQAConfig(seed=2025), banned_words=banned_words)
        _QA_GEN_CACHE[banned_words] = gen
    return gen


def _pluralize(word: str) -> str:
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and len(word) >= 2 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _build_mem_copy_distractor(
    pools: PlainEnglishQAGenerator, rng: random.Random, *, anchor_name: str | None = None
) -> str:
    name = anchor_name if (anchor_name is not None and rng.random() < 0.5) else rng.choice(pools.names)
    obj = rng.choice(pools.objects)
    col = rng.choice(pools.colors)
    loc = rng.choice(pools.places)
    mat = rng.choice(pools.materials)
    variant = rng.randrange(4)
    if variant == 0:
        return f"{name} keeps a {col} {obj} at the {loc}."
    if variant == 1:
        town = rng.choice(pools.towns)
        month = rng.choice(_MEM_COPY_MONTHS)
        return f"The festival at {town} takes place in {month}."
    if variant == 2:
        an = rng.choice(pools.animals)
        return f"{name} spotted a {col} {an} beside the {loc}."
    return f"Inside the {mat} {loc} sits a {col} {obj}."


def _sample_mem_copy_row(
    pools: PlainEnglishQAGenerator,
    rng: random.Random,
    *,
    is_positive: bool,
    n_distractors: int,
) -> tuple[str, str, list[str], str | None]:
    """Return (prompt, answer, mem_fact_texts, primary_target_fact_text_or_None)."""
    if not is_positive:
        # Negative distractor-rejection rows spanning 3 distinct formats so [NULL_MEM] cannot
        # shortcut on the presence of a "Passage:" header:
        #   (a) ~45% Passage / Question / Answer with entity-decoy distractors in [MEM]
        #   (b) ~30% Plain headerless narrative continuation with entity-decoy distractors in [MEM]
        #   (c) ~25% Question-only self-contained prompt (no Passage header) with distractors in [MEM]
        p1, p2, p3 = rng.sample(pools.names, 3)
        o1, o2, o3 = rng.sample(pools.objects, 3)
        c1, c2 = rng.sample(pools.colors, 2)
        l1, l2 = rng.sample(pools.places, 2)
        m1 = rng.choice(pools.materials)
        neg_roll = rng.random()

        if neg_roll < 0.45:
            sents = [
                f"{p1} placed a {c1} {o1} inside the {l1}.",
                f"Nearby, {p2} carried a {m1} {o2} past the {l2}.",
            ]
            rng.shuffle(sents)
            if rng.random() < 0.5:
                q_text = f"What did {p1} place inside the {l1}?"
                ans = f"{c1} {o1}"
            else:
                q_text = f"Where did {p1} place the {c1} {o1}?"
                ans = f"inside the {l1}"
            prompt = f"Passage: {' '.join(sents)}\nQuestion: {q_text}\nAnswer:"
        elif neg_roll < 0.75:
            # Headerless plain prose continuation: answer is strictly determined by local context.
            if rng.random() < 0.5:
                prompt = (
                    f"Before sunset, {p1} packed a {m1} {o1} and walked down to the {l1}. "
                    f"Once at the {l1}, {p1} unpacked the"
                )
                ans = f"{m1} {o1}."
            else:
                prompt = (
                    f"Along the quiet trail toward the {l2}, {p2} spotted a {c1} {o1} beside a {c2} {o2}. "
                    f"Carefully, {p2} lifted the {c1}"
                )
                ans = f"{o1}."
        else:
            # Question-only self-contained row (NO Passage: header) so [NULL_MEM] stays quiet on
            # unrelated Question:/Answer: queries too.
            if rng.random() < 0.5:
                prompt = (
                    f"Question: In the list '{c1} {o1} and {c2} {o2}', what color is the {o1}?\n"
                    "Answer:"
                )
                ans = c1
            else:
                prompt = (
                    f"Question: In the sequence '{p1}, {p2}, {p3}', which name comes first?\n"
                    "Answer:"
                )
                ans = p1

        dists = [_build_mem_copy_distractor(pools, rng, anchor_name=p1)]
        while len(dists) < n_distractors:
            cand = f"{p2} polished a {c2} {o3}." if len(dists) == 1 else _build_mem_copy_distractor(pools, rng)
            if cand not in dists:
                dists.append(cand)
        return prompt, ans, dists, None

    # Positive rows:
    #   ~22% Zero-leakage structured choice lookup (SAMPLE:/CUE:/ARRAY:/ANSWER:) paired with
    #        plain-English [MEM] facts so structured queries align with natural episode keys.
    #   ~43% 1-hop plain-English exact fact copy
    #   ~35% 2-hop plain-English chained recall across two [MEM] episodes
    pos_roll = rng.random()
    if pos_roll < 0.22:
        p1, p2 = rng.sample(pools.names, 2)
        o_choices = rng.sample(pools.objects, 4)
        o_target = o_choices[0]
        l1 = rng.choice(pools.places)
        m1 = rng.choice(pools.materials)
        c_choices = rng.sample(pools.colors, 4)
        c_target = c_choices[0]
        town = rng.choice(pools.towns)
        month_choices = rng.sample(_MEM_COPY_MONTHS, 4)
        month_target = month_choices[0]
        sep = rng.choice((" | ", ", "))

        struct_kind = rng.randrange(3)
        if struct_kind == 0:
            fact1 = f"{p1} keeps a {m1} {o_target} at the {l1}."
            opts = list(o_choices)
            rng.shuffle(opts)
            prompt = f"SAMPLE: {p1}\nARRAY: {sep.join(opts)}\nANSWER:"
            ans = o_target
        elif struct_kind == 1:
            fact1 = f"The banner of {town} is painted {c_target}."
            opts = list(c_choices)
            rng.shuffle(opts)
            prompt = f"CUE: Find the banner color for {town}\nARRAY: {sep.join(opts)}\nANSWER:"
            ans = c_target
        else:
            fact1 = f"The town of {town} holds its autumn market in {month_target}."
            opts = list(month_choices)
            rng.shuffle(opts)
            prompt = f"CUE: Find the autumn market month for {town}\nARRAY: {sep.join(opts)}\nANSWER:"
            ans = month_target

        dists = [_build_mem_copy_distractor(pools, rng, anchor_name=p2)]
        while len(dists) < n_distractors:
            d = _build_mem_copy_distractor(pools, rng)
            if d != fact1 and d not in dists and o_target not in d:
                dists.append(d)
        return prompt, ans, [fact1, *dists], fact1

    if pos_roll < 0.65:
        p1, p2 = rng.sample(pools.names, 2)
        o1 = rng.choice(pools.objects)
        c1 = rng.choice(pools.colors)
        m1 = rng.choice(pools.materials)
        l1, l2 = rng.sample(pools.places, 2)
        town = rng.choice(pools.towns)
        an1 = rng.choice(pools.animals)
        variant = rng.randrange(5)
        if variant == 0:
            fact1 = f"{p1} keeps a {m1} {o1} in the {l1}."
            if rng.random() < 0.22:
                prompt = f"According to the ledger, {p1} keeps a {m1} {o1}"
                ans = f"in the {l1}."
            else:
                prompt = f"Question: What does {p1} keep in the {l1}?\nAnswer:"
                ans = f"{m1} {o1}"
        elif variant == 1:
            month = rng.choice(_MEM_COPY_MONTHS)
            fact1 = f"The town of {town} holds its lantern festival in {month}."
            if rng.random() < 0.22:
                prompt = f"Every year, the town of {town} holds its lantern festival in"
                ans = f"{month}."
            else:
                prompt = f"Question: In which month does {town} hold its lantern festival?\nAnswer:"
                ans = month
        elif variant == 2:
            day = rng.choice(_MEM_COPY_DAYS)
            fact1 = f"The ferry from {town} departs every {day} at dawn."
            prompt = f"Question: On which day does the ferry from {town} depart?\nAnswer:"
            ans = day
        elif variant == 3:
            an_pl = _pluralize(an1)
            fact1 = f"{p1} breeds tame {an_pl} on the {l1}."
            prompt = f"Question: Which creature does {p1} breed on the {l1}?\nAnswer:"
            ans = an_pl
        else:
            fact1 = f"For {p2}, {p1} carved a tiny {c1} {an1}."
            prompt = f"Question: For whom did {p1} carve a tiny {c1} {an1}?\nAnswer:"
            ans = p2

        dists: list[str] = [_build_mem_copy_distractor(pools, rng, anchor_name=p1)]
        while len(dists) < n_distractors:
            d = _build_mem_copy_distractor(pools, rng)
            if d != fact1 and d not in dists:
                dists.append(d)
        return prompt, ans, [fact1, *dists], fact1

    # 2-hop chained recall strictly across two [MEM] episodes.
    hop_kind = rng.randrange(4)
    if hop_kind == 0:
        p1, p2 = rng.sample(pools.names, 2)
        c1 = rng.choice(pools.colors)
        o1 = rng.choice(pools.objects)
        l1 = rng.choice(pools.places)
        fact1 = f"{p1} handed a {c1} {o1} to {p2}."
        fact2 = f"{p2} carried that {c1} {o1} to the {l1}."
        prompt = f"Question: Where did {p1}'s {c1} {o1} end up?\nAnswer:"
        ans = f"at the {l1}"
        anchor = p1
    elif hop_kind == 1:
        m1, m2 = rng.sample(pools.materials, 2)
        ct1, ct2 = rng.sample(pools.containers, 2)
        c1 = rng.choice(pools.colors)
        o1 = rng.choice([o for o in pools.objects if o not in (ct1, ct2)])
        fact1 = f"The {m1} {ct1} holds a {m2} {ct2}."
        fact2 = f"Inside the {m2} {ct2} sits a {c1} {o1}."
        prompt = f"Question: What sits inside the {m1} {ct1}'s {ct2}?\nAnswer:"
        ans = f"{c1} {o1}"
        anchor = None
    elif hop_kind == 2:
        p1, p2 = rng.sample(pools.names, 2)
        an1 = rng.choice(pools.animals)
        adj1 = rng.choice(pools.attributes)
        pn1 = rng.choice(pools.pet_names)
        fact1 = f"{p1} gave a {adj1} {an1} to {p2}."
        fact2 = f"{p2} named the {an1} {pn1}."
        prompt = f"Question: What did {p2} name {p1}'s {an1}?\nAnswer:"
        ans = pn1
        anchor = p1
    else:
        t1, t2 = rng.sample(pools.towns, 2)
        c1 = rng.choice(pools.colors)
        pl1 = rng.choice(pools.plants)
        fact1 = f"The ferry from {t1} sails directly to {t2}."
        fact2 = f"The town of {t2} grows {c1} {pl1}."
        prompt = f"Question: What does the ferry's destination from {t1} grow?\nAnswer:"
        ans = f"{c1} {pl1}"
        anchor = None

    dists = []
    while len(dists) < max(2, n_distractors - 1):
        d = _build_mem_copy_distractor(pools, rng, anchor_name=anchor)
        if d not in (fact1, fact2) and d not in dists:
            dists.append(d)
    return prompt, ans, [fact1, fact2, *dists], fact1


def build_memory_copy_batch(
    tokenizer: DevelopmentalTokenizer,
    *,
    batch_size: int,
    rng: random.Random,
    reg_ids: tuple[int, ...] = (3, 4, 5, 6),
    mtp_k: int = 4,
    chunk_size: int = 128,
    k_mem: int = 96,
    max_seq_len: int = 256,
    positive_frac: float = 0.625,
    n_distractors_min: int = 2,
    n_distractors_max: int = 4,
    banned_words: frozenset[str] | None = None,
) -> tuple[CollatedBatch, EpisodicMemoryBatch]:
    """Build a zero-leakage Memory-Copy + Distractor-Rejection training batch.

    - Positive rows (~62.5%): place 1-2 answer-bearing non-benchmark facts + 2-4 distractors
      into `[MEM]` and train the model to copy or 2-hop chain the answer into `Answer:` or
      natural continuation (with `target_pos_ep_idx >= 0` for InfoNCE alignment).
    - Negative rows (~37.5%): place ONLY irrelevant distractors (including surface-entity decoys)
      into `[MEM]` while answering a self-contained in-context `Passage:` question, teaching
      `[NULL_MEM]` when to silence memory (`target_pos_ep_idx = -1`).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    pools = _get_qa_pools(banned_words)
    store = TokenIdEpisodicStore(max_episodes=max(256, batch_size * 8), key_dim=128)

    # Ensure both positive copy rows and negative distractor-rejection rows appear when batch_size >= 2.
    pos_flags = [rng.random() < positive_frac for _ in range(batch_size)]
    if batch_size >= 2:
        if not any(pos_flags):
            pos_flags[0] = True
        if all(pos_flags):
            pos_flags[-1] = False

    row_encoded: list[tuple[list[int], list[int], list[int], int]] = []
    for is_pos in pos_flags:
        n_dist = rng.randint(n_distractors_min, max(n_distractors_min, n_distractors_max))
        prompt, ans, mem_texts, target_fact = _sample_mem_copy_row(
            pools, rng, is_positive=is_pos, n_distractors=n_dist
        )

        # Keep required facts guaranteed inside k_mem budget before shuffling fitted episodes.
        fitted_eids: list[int] = []
        used_tokens = 0
        target_eid = -1
        for txt in mem_texts:
            ep_toks = tokenizer.encode(txt)
            if fitted_eids and used_tokens + len(ep_toks) > k_mem:
                if txt != target_fact:
                    continue
            eid = store.add_episode(txt, ep_toks, surprise=5.0 if txt == target_fact else 1.0)
            if txt == target_fact and target_eid == -1:
                target_eid = eid
            fitted_eids.append(eid)
            used_tokens += len(ep_toks)
        rng.shuffle(fitted_eids)

        p_ids = tokenizer.encode(prompt)
        full = tokenizer.encode(f"{prompt} {ans}")
        ans_ids = full[len(p_ids) :] if full[: len(p_ids)] == p_ids else tokenizer.encode(f" {ans}")
        ans_with_eos = [*ans_ids, tokenizer.eos_id]
        row_encoded.append((p_ids, ans_with_eos, fitted_eids, target_eid))

    k_reg = len(reg_ids)
    n_aux = max(0, mtp_k - 1)
    pad_id = tokenizer.pad_id

    max_p = max(len(p) for p, _, _, _ in row_encoded)
    max_a = max(len(a) for _, a, _, _ in row_encoded)
    prefix_len = min(max_p, max(8, max_seq_len - k_reg - max_a - 1))
    t_len = min(max_seq_len, max(32, prefix_len + k_reg + max_a))
    suffix_start = prefix_len + k_reg
    max_sup_len = (t_len + 1) - suffix_start

    input_ids = np.full((batch_size, t_len), pad_id, dtype=np.int64)
    ntp_labels = np.full((batch_size, t_len), IGNORE_INDEX, dtype=np.int64)
    mtp_labels = np.full((batch_size, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)
    base_allow = build_prefix_lm_allow_mask(t_len, prefix_len)
    allow_mask = np.broadcast_to(base_allow[None, :, :], (batch_size, t_len, t_len)).copy()

    n_chunks = (t_len + chunk_size - 1) // chunk_size
    chunk_ep_ids: list[list[list[int]]] = [[[] for _ in range(n_chunks)] for _ in range(batch_size)]
    target_eids: list[int] = []

    for b, (p_ids, a_ids, ep_list, tgt_eid) in enumerate(row_encoded):
        p_trim = p_ids[-prefix_len:]
        pad_end = prefix_len - len(p_trim)
        a_trim = a_ids[:max_sup_len]
        sup_len = len(a_trim)

        seq = np.full((t_len + 1,), pad_id, dtype=np.int64)
        seq[pad_end:prefix_len] = p_trim
        seq[prefix_len:suffix_start] = reg_ids
        seq[suffix_start : suffix_start + sup_len] = a_trim

        input_ids[b] = seq[:t_len]
        if pad_end > 0:
            allow_mask[b, :, :pad_end] = False
            allow_mask[b, :pad_end, :] = False
            idx_pad = np.arange(pad_end)
            allow_mask[b, idx_pad, idx_pad] = True

        first_pred_pos = suffix_start - 1
        ntp_labels[b, first_pred_pos : first_pred_pos + sup_len] = seq[
            first_pred_pos + 1 : first_pred_pos + 1 + sup_len
        ]
        for h_idx in range(n_aux):
            horizon = h_idx + 2
            end_pos = min(t_len + 1 - horizon, first_pred_pos + sup_len - (horizon - 1))
            if end_pos > first_pred_pos:
                mtp_labels[b, h_idx, first_pred_pos:end_pos] = seq[
                    first_pred_pos + horizon : end_pos + horizon
                ]

        for c in range(n_chunks):
            chunk_ep_ids[b][c] = list(ep_list)
        target_eids.append(tgt_eid)

    collated = CollatedBatch(
        mode="mem_copy",
        input_ids=input_ids,
        ntp_labels=ntp_labels,
        mtp_labels=mtp_labels,
        prefix_len=prefix_len,
        attention_allow_mask=allow_mask,
    )
    mem_batch = pack_chunk_episodes(
        store,
        chunk_ep_ids,
        chunk_size=chunk_size,
        k_mem=k_mem,
        pad_id=pad_id,
        target_episode_ids=target_eids,
    )
    assert mem_batch is not None
    return collated, mem_batch


class AsyncMemoryPrefetcher:
    """Multi-worker FIFO background prefetcher overlapping CPU collation/retrieval with GPU compute."""

    def __init__(self, max_workers: int = 2) -> None:
        self._max_workers = max(1, max_workers)
        self._executor = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="mem_prefetch")
        self._pending: deque[Future[_T]] = deque()

    def submit(self, fn: Callable[[], _T]) -> None:
        if len(self._pending) >= self._max_workers:
            raise RuntimeError(
                f"Prefetch queue full ({len(self._pending)}/{self._max_workers}); call take() before submitting."
            )
        self._pending.append(self._executor.submit(fn))

    def take(self) -> _T:
        if not self._pending:
            raise RuntimeError("No pending prefetch task to retrieve.")
        return self._pending.popleft().result()

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def close(self) -> None:
        while self._pending:
            self._pending.popleft().cancel()
        self._executor.shutdown(wait=False)

    def __enter__(self) -> AsyncMemoryPrefetcher:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
