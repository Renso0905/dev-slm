"""Causal NTP (<reg_0..3>), Prefix-LM, and Prefix-LM Span-Infilling FIM collator."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

IGNORE_INDEX = -100
DEFAULT_FIM_SENTINEL_ID = 10  # Reserved <ctrl_10> slot in the 4,096-vocab tokenizer.


@dataclass(frozen=True)
class CollatedBatch:
    """One collated training step (Causal NTP, Prefix-LM, or Prefix-LM Span-Infilling FIM)."""

    mode: str  # "causal_ntp", "prefix_lm", or "prefix_fim"
    input_ids: np.ndarray  # [B, T] int64
    ntp_labels: np.ndarray  # [B, T] int64 (-100 masked)
    mtp_labels: np.ndarray  # [B, mtp_k - 1, T] int64 (-100 masked)
    prefix_len: int | None  # None for Causal NTP; P (bidir prefix length) for Prefix-LM / FIM
    attention_allow_mask: np.ndarray | None  # None -> is_causal=True; [T, T] bool for Prefix-LM / FIM
    ntp_ref_nll: np.ndarray | None = None  # [B, T] float32 optional Self-RHO reference NLL
    mtp_ref_nll: np.ndarray | None = None  # [B, mtp_k - 1, T] float32 optional Self-RHO reference NLL
    ntp_weight_floor: np.ndarray | None = None  # [B, T] float32 optional frequency-based floor
    mtp_weight_floor: np.ndarray | None = None  # [B, mtp_k - 1, T] float32 optional frequency-based floor


def build_prefix_lm_allow_mask(seq_len: int, prefix_len: int) -> np.ndarray:
    """Build [T, T] bool allow-mask: 0..P-1 bidirectional, P..T-1 strictly causal."""
    if not (0 < prefix_len < seq_len):
        raise ValueError(f"prefix_len ({prefix_len}) must satisfy 0 < P < seq_len ({seq_len})")
    idx = np.arange(seq_len)
    causal = idx[:, None] >= idx[None, :]
    bidir_prefix = (idx[:, None] < prefix_len) & (idx[None, :] < prefix_len)
    return causal | bidir_prefix


def _insert_causal_reg_tokens(
    raw_seq: np.ndarray,
    *,
    seq_len: int,
    reg_ids: tuple[int, ...],
    boundary_token_ids: frozenset[int],
    min_insertions: int,
    max_insertions: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Insert <reg_0..3> after 2-4 clause boundaries; return (seq, orig_idx) of length seq_len + 1."""
    k_reg = len(reg_ids)
    tokens = raw_seq.tolist()
    if len(tokens) < seq_len + 1:
        raise ValueError(f"Raw sequence length {len(tokens)} < required {seq_len + 1}")

    usable = seq_len - k_reg * max_insertions - 4
    if usable <= 8 or max_insertions <= 0:
        out_seq = np.asarray(tokens[: seq_len + 1], dtype=np.int64)
        out_idx = np.arange(seq_len + 1, dtype=np.int64)
        return out_seq, out_idx

    # Only pick the final token of any contiguous boundary run (e.g. ".\n" or "\n\n") so
    # <reg_0..3> is never wedged between "." and "\n" or inside a paragraph break.
    candidates = [
        i
        for i in range(4, usable)
        if tokens[i] in boundary_token_ids
        and (i + 1 >= usable or tokens[i + 1] not in boundary_token_ids)
    ]
    n_insert = rng.randint(min_insertions, max_insertions)

    chosen: list[int] = []
    if len(candidates) >= n_insert:
        chosen = sorted(rng.sample(candidates, n_insert))
    elif candidates:
        chosen = sorted(candidates)
    else:
        step = max(8, usable // (n_insert + 1))
        chosen = [step * (j + 1) for j in range(n_insert) if step * (j + 1) < usable]

    out: list[int] = []
    orig_idx: list[int] = []
    chosen_set = set(chosen)
    for idx, tok in enumerate(tokens):
        out.append(tok)
        orig_idx.append(idx)
        if idx in chosen_set:
            out.extend(reg_ids)
            orig_idx.extend([-1] * k_reg)
        if len(out) >= seq_len + 1:
            break
    return (
        np.asarray(out[: seq_len + 1], dtype=np.int64),
        np.asarray(orig_idx[: seq_len + 1], dtype=np.int64),
    )


def _shuffle_prefix_sentences(
    prefix_tokens: np.ndarray,
    prefix_orig_idx: np.ndarray,
    *,
    sentence_end_ids: frozenset[int],
    rng: random.Random,
    eos_id: int | None = None,
    newline_id: int | None = None,
    digit_ids: frozenset[int] = frozenset(),
) -> tuple[np.ndarray, np.ndarray]:
    """Safely permute complete sentence spans inside a single-document bidirectional Prefix-LM prefix.

    Never reverses words, never crosses `<eos>` document boundaries, never splits on bare newlines,
    and never splits numbered list prefixes like `1.` / `2.`.
    """
    if not sentence_end_ids or len(prefix_tokens) < 12:
        return prefix_tokens, prefix_orig_idx
    if eos_id is not None and np.any(prefix_tokens == eos_id):
        return prefix_tokens, prefix_orig_idx
    # Only split on true sentence-ending punctuation (never bare newlines, which shred lists/Q&A).
    punct_end_ids = sentence_end_ids - ({newline_id} if newline_id is not None else set())
    if not punct_end_ids:
        return prefix_tokens, prefix_orig_idx

    spans: list[tuple[int, int]] = []
    start = 0
    n = len(prefix_tokens)
    i = 0
    while i < n:
        tok_i = int(prefix_tokens[i])
        if tok_i in punct_end_ids:
            # Skip numbered list markers like "1." / "2." and very short (<4 tok) fragments.
            if (i > start and int(prefix_tokens[i - 1]) in digit_ids) or (i - start) < 3:
                i += 1
                continue
            # Coalesce trailing boundary/newline runs (e.g. ".\n\n") onto the preceding sentence span.
            end = i + 1
            while end < n and int(prefix_tokens[end]) in sentence_end_ids:
                end += 1
            spans.append((start, end))
            start = end
            i = end
        else:
            i += 1
    if len(spans) < 2:
        return prefix_tokens, prefix_orig_idx

    # Keep any trailing partial sentence fragment pinned at the end of the prefix so continuity
    # across the prefix/suffix boundary is preserved.
    perm_spans = list(spans)
    rng.shuffle(perm_spans)
    if perm_spans == spans and len(perm_spans) >= 2:
        perm_spans[0], perm_spans[1] = perm_spans[1], perm_spans[0]

    tok_parts = [prefix_tokens[a:b] for a, b in perm_spans]
    idx_parts = [prefix_orig_idx[a:b] for a, b in perm_spans]
    if start < n:
        tok_parts.append(prefix_tokens[start:n])
        idx_parts.append(prefix_orig_idx[start:n])
    return np.concatenate(tok_parts), np.concatenate(idx_parts)


def _extract_aligned_ref_nll(
    ref_nll_row: np.ndarray,
    orig_idx: np.ndarray,
    ntp_labels_row: np.ndarray,
    mtp_labels_row: np.ndarray,
    t_len: int,
    n_aux: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map per-token raw shard reference NLL onto collated NTP and MTP target positions."""
    ntp_ref = np.zeros((t_len,), dtype=np.float32)
    mtp_ref = np.zeros((n_aux, t_len), dtype=np.float32)
    ref_len = len(ref_nll_row)

    ntp_orig = orig_idx[1 : t_len + 1]
    ntp_valid = (ntp_labels_row != IGNORE_INDEX) & (ntp_orig >= 0) & (ntp_orig < ref_len)
    if np.any(ntp_valid):
        ntp_ref[ntp_valid] = ref_nll_row[ntp_orig[ntp_valid]]

    for h_idx in range(n_aux):
        horizon = h_idx + 2
        valid_len = t_len + 1 - horizon
        if valid_len <= 0:
            continue
        m_orig = orig_idx[horizon : horizon + valid_len]
        m_valid = (mtp_labels_row[h_idx, :valid_len] != IGNORE_INDEX) & (m_orig >= 0) & (m_orig < ref_len)
        if np.any(m_valid):
            mtp_ref[h_idx, :valid_len][m_valid] = ref_nll_row[m_orig[m_valid]]

    return ntp_ref, mtp_ref


def _lookup_vocab_floors(
    vocab_weight_floor: np.ndarray,
    ntp_labels: np.ndarray,
    mtp_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather token-level frequency floors for valid NTP and MTP target labels."""
    v_size = len(vocab_weight_floor)
    safe_ntp = np.clip(ntp_labels, 0, v_size - 1)
    ntp_floor = np.where(ntp_labels != IGNORE_INDEX, vocab_weight_floor[safe_ntp], 0.0).astype(
        np.float32, copy=False
    )
    safe_mtp = np.clip(mtp_labels, 0, v_size - 1)
    mtp_floor = np.where(mtp_labels != IGNORE_INDEX, vocab_weight_floor[safe_mtp], 0.0).astype(
        np.float32, copy=False
    )
    return ntp_floor, mtp_floor


class DevelopmentalCollator:
    """Collates uint16/int64 windows into Causal NTP, Prefix-LM, or Prefix-LM Span-Infilling FIM."""

    def __init__(
        self,
        *,
        seq_len: int = 1024,
        reg_ids: Sequence[int] = (3, 4, 5, 6),
        boundary_token_ids: Sequence[int] = (),
        colon_token_id: int | None = None,
        eos_id: int | None = 1,
        newline_token_id: int | None = None,
        digit_token_ids: Sequence[int] = (),
        prefix_lm_prob: float = 0.25,
        fim_prob: float = 0.0,
        fim_sentinel_id: int = DEFAULT_FIM_SENTINEL_ID,
        prefix_sentence_shuffle_prob: float = 0.0,
        sentence_end_ids: Sequence[int] = (),
        mtp_k: int = 4,
        min_reg_insertions: int = 2,
        max_reg_insertions: int = 4,
        min_fim_span: int = 4,
        max_fim_span: int = 24,
        seed: int = 42,
    ) -> None:
        if seq_len < 32:
            raise ValueError("seq_len must be >= 32")
        if mtp_k < 1:
            raise ValueError("mtp_k must be >= 1")
        if prefix_lm_prob < 0.0 or fim_prob < 0.0 or (prefix_lm_prob + fim_prob) > 1.0 + 1e-9:
            raise ValueError(
                f"prefix_lm_prob ({prefix_lm_prob}) + fim_prob ({fim_prob}) must lie in [0.0, 1.0]"
            )
        self.seq_len = seq_len
        self.reg_ids = tuple(int(x) for x in reg_ids)
        self.reg_id_set = frozenset(self.reg_ids)
        base_bounds = {int(x) for x in boundary_token_ids}
        if colon_token_id is not None:
            base_bounds.add(int(colon_token_id))
        self.boundary_token_ids = frozenset(base_bounds)
        self.colon_token_id = int(colon_token_id) if colon_token_id is not None else None
        self.eos_id = int(eos_id) if eos_id is not None else None
        self.newline_token_id = int(newline_token_id) if newline_token_id is not None else None
        self.digit_token_ids = frozenset(int(x) for x in digit_token_ids)
        self.sentence_end_ids = frozenset(int(x) for x in (sentence_end_ids or boundary_token_ids))
        self.prefix_lm_prob = float(prefix_lm_prob)
        self.fim_prob = float(fim_prob)
        self.fim_sentinel_id = int(fim_sentinel_id)
        self.prefix_sentence_shuffle_prob = float(prefix_sentence_shuffle_prob)
        self.mtp_k = mtp_k
        self.min_reg_insertions = min_reg_insertions
        self.max_reg_insertions = max_reg_insertions
        self.min_fim_span = max(1, int(min_fim_span))
        self.max_fim_span = max(self.min_fim_span, int(max_fim_span))
        self._rng = random.Random(seed)

    def collate_batch(
        self,
        raw_windows: Sequence[np.ndarray],
        *,
        force_mode: str | None = None,
        raw_ref_nll: Sequence[np.ndarray] | None = None,
        vocab_weight_floor: np.ndarray | None = None,
    ) -> CollatedBatch:
        """Collate a batch of windows (each length >= seq_len + 1)."""
        if not raw_windows:
            raise ValueError("raw_windows cannot be empty")
        if raw_ref_nll is not None and len(raw_ref_nll) != len(raw_windows):
            raise ValueError("raw_ref_nll length must match raw_windows length")
        mode = force_mode
        if mode is None:
            r = self._rng.random()
            if r < self.fim_prob:
                mode = "prefix_fim"
            elif r < self.fim_prob + self.prefix_lm_prob:
                mode = "prefix_lm"
            else:
                mode = "causal_ntp"
        if mode == "causal_ntp":
            return self._collate_causal_ntp(
                raw_windows,
                raw_ref_nll=raw_ref_nll,
                vocab_weight_floor=vocab_weight_floor,
            )
        if mode == "prefix_lm":
            return self._collate_prefix_lm(
                raw_windows,
                raw_ref_nll=raw_ref_nll,
                vocab_weight_floor=vocab_weight_floor,
            )
        if mode == "prefix_fim":
            return self._collate_prefix_fim(
                raw_windows,
                raw_ref_nll=raw_ref_nll,
                vocab_weight_floor=vocab_weight_floor,
            )
        raise ValueError(f"Unknown mode: {mode}")

    def _collate_causal_ntp(
        self,
        raw_windows: Sequence[np.ndarray],
        *,
        raw_ref_nll: Sequence[np.ndarray] | None = None,
        vocab_weight_floor: np.ndarray | None = None,
    ) -> CollatedBatch:
        bsz = len(raw_windows)
        t_len = self.seq_len
        n_aux = max(0, self.mtp_k - 1)

        input_ids = np.empty((bsz, t_len), dtype=np.int64)
        ntp_labels = np.full((bsz, t_len), IGNORE_INDEX, dtype=np.int64)
        mtp_labels = np.full((bsz, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)
        ntp_ref_nll = np.zeros((bsz, t_len), dtype=np.float32) if raw_ref_nll is not None else None
        mtp_ref_nll = np.zeros((bsz, n_aux, t_len), dtype=np.float32) if raw_ref_nll is not None else None

        reg_arr = np.asarray(self.reg_ids, dtype=np.int64)
        non_final_regs = (
            np.asarray(self.reg_ids[:-1], dtype=np.int64) if len(self.reg_ids) > 1 else np.empty(0, dtype=np.int64)
        )

        for b, win in enumerate(raw_windows):
            seq, orig_idx = _insert_causal_reg_tokens(
                win,
                seq_len=t_len,
                reg_ids=self.reg_ids,
                boundary_token_ids=self.boundary_token_ids,
                min_insertions=self.min_reg_insertions,
                max_insertions=self.max_reg_insertions,
                rng=self._rng,
            )
            inp = seq[:t_len]
            input_ids[b] = inp
            is_reg_seq = np.isin(seq, reg_arr)
            ntp_tgt = seq[1 : t_len + 1]
            ntp_labels[b] = np.where(is_reg_seq[1 : t_len + 1], IGNORE_INDEX, ntp_tgt)

            non_final_mask = np.isin(inp, non_final_regs) if non_final_regs.size > 0 else np.zeros(t_len, dtype=bool)
            for h_idx in range(n_aux):
                horizon = h_idx + 2
                valid_len = t_len + 1 - horizon
                if valid_len <= 0:
                    continue
                mtgt = seq[horizon : horizon + valid_len]
                bad = non_final_mask[:valid_len] | is_reg_seq[horizon : horizon + valid_len]
                mtp_labels[b, h_idx, :valid_len] = np.where(bad, IGNORE_INDEX, mtgt)

            if raw_ref_nll is not None and ntp_ref_nll is not None and mtp_ref_nll is not None:
                n_ref, m_ref = _extract_aligned_ref_nll(
                    raw_ref_nll[b], orig_idx, ntp_labels[b], mtp_labels[b], t_len, n_aux
                )
                ntp_ref_nll[b] = n_ref
                mtp_ref_nll[b] = m_ref

        ntp_floor, mtp_floor = (
            _lookup_vocab_floors(vocab_weight_floor, ntp_labels, mtp_labels)
            if vocab_weight_floor is not None
            else (None, None)
        )
        return CollatedBatch(
            mode="causal_ntp",
            input_ids=input_ids,
            ntp_labels=ntp_labels,
            mtp_labels=mtp_labels,
            prefix_len=None,
            attention_allow_mask=None,
            ntp_ref_nll=ntp_ref_nll,
            mtp_ref_nll=mtp_ref_nll,
            ntp_weight_floor=ntp_floor,
            mtp_weight_floor=mtp_floor,
        )

    def _collate_prefix_lm(
        self,
        raw_windows: Sequence[np.ndarray],
        *,
        raw_ref_nll: Sequence[np.ndarray] | None = None,
        vocab_weight_floor: np.ndarray | None = None,
    ) -> CollatedBatch:
        bsz = len(raw_windows)
        t_len = self.seq_len
        k_reg = len(self.reg_ids)
        n_aux = max(0, self.mtp_k - 1)

        min_p = min(64, max(8, t_len // 8))
        max_p = max(min_p, t_len - min_p - k_reg)
        prefix_len = self._rng.randint(min_p, max_p)
        suffix_start = prefix_len + k_reg

        input_ids = np.empty((bsz, t_len), dtype=np.int64)
        ntp_labels = np.full((bsz, t_len), IGNORE_INDEX, dtype=np.int64)
        mtp_labels = np.full((bsz, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)
        ntp_ref_nll = np.zeros((bsz, t_len), dtype=np.float32) if raw_ref_nll is not None else None
        mtp_ref_nll = np.zeros((bsz, n_aux, t_len), dtype=np.float32) if raw_ref_nll is not None else None
        reg_arr = np.asarray(self.reg_ids, dtype=np.int64)
        reg_orig = np.full((k_reg,), -1, dtype=np.int64)

        for b, win in enumerate(raw_windows):
            if len(win) < t_len + 1:
                raise ValueError(f"Raw window length {len(win)} < required {t_len + 1}")
            need_suffix = (t_len + 1) - suffix_start
            prefix_toks = np.asarray(win[:prefix_len], dtype=np.int64)
            prefix_orig = np.arange(prefix_len, dtype=np.int64)
            if (
                self.prefix_sentence_shuffle_prob > 0.0
                and self._rng.random() < self.prefix_sentence_shuffle_prob
            ):
                prefix_toks, prefix_orig = _shuffle_prefix_sentences(
                    prefix_toks,
                    prefix_orig,
                    sentence_end_ids=self.sentence_end_ids,
                    rng=self._rng,
                    eos_id=self.eos_id,
                    newline_id=self.newline_token_id,
                    digit_ids=self.digit_token_ids,
                )

            suffix_toks = np.asarray(win[prefix_len : prefix_len + need_suffix], dtype=np.int64)
            suffix_orig = np.arange(prefix_len, prefix_len + need_suffix, dtype=np.int64)
            seq = np.concatenate([prefix_toks, reg_arr, suffix_toks])
            orig_idx = np.concatenate([prefix_orig, reg_orig, suffix_orig])

            input_ids[b] = seq[:t_len]
            first_pred_pos = suffix_start - 1
            ntp_labels[b, first_pred_pos:] = seq[first_pred_pos + 1 : t_len + 1]
            for h_idx in range(n_aux):
                horizon = h_idx + 2
                end_pos = t_len + 1 - horizon
                if end_pos > first_pred_pos:
                    mtp_labels[b, h_idx, first_pred_pos:end_pos] = seq[
                        first_pred_pos + horizon : end_pos + horizon
                    ]

            if raw_ref_nll is not None and ntp_ref_nll is not None and mtp_ref_nll is not None:
                n_ref, m_ref = _extract_aligned_ref_nll(
                    raw_ref_nll[b], orig_idx, ntp_labels[b], mtp_labels[b], t_len, n_aux
                )
                ntp_ref_nll[b] = n_ref
                mtp_ref_nll[b] = m_ref

        allow_mask = build_prefix_lm_allow_mask(t_len, prefix_len)
        ntp_floor, mtp_floor = (
            _lookup_vocab_floors(vocab_weight_floor, ntp_labels, mtp_labels)
            if vocab_weight_floor is not None
            else (None, None)
        )
        return CollatedBatch(
            mode="prefix_lm",
            input_ids=input_ids,
            ntp_labels=ntp_labels,
            mtp_labels=mtp_labels,
            prefix_len=prefix_len,
            attention_allow_mask=allow_mask,
            ntp_ref_nll=ntp_ref_nll,
            mtp_ref_nll=mtp_ref_nll,
            ntp_weight_floor=ntp_floor,
            mtp_weight_floor=mtp_floor,
        )

    def _collate_prefix_fim(
        self,
        raw_windows: Sequence[np.ndarray],
        *,
        raw_ref_nll: Sequence[np.ndarray] | None = None,
        vocab_weight_floor: np.ndarray | None = None,
    ) -> CollatedBatch:
        """Batch-shared Prefix-LM Span-Infilling FIM (100% shifted t -> t+1..t+4, zero leakage).

        Layout per row (shared prefix_len P across the batch -> single 2 MB [T, T] allow_mask):
          - Bidirectional prefix [0 .. P-1]:
              win[0 : s_start] + [<fim_sentinel>] + win[s_start + span_len : P - 1 + span_len]
          - Registers [P .. P+k_reg-1]: <reg_0..3>
          - Causal suffix [P+k_reg .. T]:
              win[s_start : s_start + span_len] + [<fim_sentinel>] + win[P - 1 + span_len : ...]
        Every supervised suffix token is strictly disjoint from the prefix (zero copying shortcut).
        """
        bsz = len(raw_windows)
        t_len = self.seq_len
        k_reg = len(self.reg_ids)
        n_aux = max(0, self.mtp_k - 1)

        min_p = min(64, max(8, t_len // 8))
        max_p = max(min_p, t_len - min_p - k_reg)
        prefix_len = self._rng.randint(min_p, max_p)
        suffix_start = prefix_len + k_reg
        need_suffix = (t_len + 1) - suffix_start

        input_ids = np.empty((bsz, t_len), dtype=np.int64)
        ntp_labels = np.full((bsz, t_len), IGNORE_INDEX, dtype=np.int64)
        mtp_labels = np.full((bsz, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)
        ntp_ref_nll = np.zeros((bsz, t_len), dtype=np.float32) if raw_ref_nll is not None else None
        mtp_ref_nll = np.zeros((bsz, n_aux, t_len), dtype=np.float32) if raw_ref_nll is not None else None

        reg_arr = np.asarray(self.reg_ids, dtype=np.int64)
        reg_orig = np.full((k_reg,), -1, dtype=np.int64)
        sent_arr = np.asarray([self.fim_sentinel_id], dtype=np.int64)
        sent_orig = np.asarray([-1], dtype=np.int64)

        max_span_allowed = min(self.max_fim_span, need_suffix - 2, prefix_len - 2, t_len + 1 - prefix_len)
        min_span_allowed = min(self.min_fim_span, max(1, max_span_allowed))

        for b, win in enumerate(raw_windows):
            if len(win) < t_len + 1:
                raise ValueError(f"Raw window length {len(win)} < required {t_len + 1}")
            win_arr = np.asarray(win, dtype=np.int64)

            if max_span_allowed < 1 or prefix_len < 4:
                # Tiny fallback: behave identically to standard Prefix-LM.
                seq = np.concatenate([win_arr[:prefix_len], reg_arr, win_arr[prefix_len : prefix_len + need_suffix]])
                orig_idx = np.concatenate(
                    [
                        np.arange(prefix_len, dtype=np.int64),
                        reg_orig,
                        np.arange(prefix_len, prefix_len + need_suffix, dtype=np.int64),
                    ]
                )
            else:
                span_len = self._rng.randint(min_span_allowed, max_span_allowed)
                s_start = self._rng.randint(1, prefix_len - 2)
                s_end = s_start + span_len
                right_end = prefix_len - 1 + span_len
                rem_tail = need_suffix - span_len - 1

                seq = np.concatenate(
                    [
                        win_arr[0:s_start],
                        sent_arr,
                        win_arr[s_end:right_end],
                        reg_arr,
                        win_arr[s_start:s_end],
                        sent_arr,
                        win_arr[right_end : right_end + rem_tail],
                    ]
                )
                orig_idx = np.concatenate(
                    [
                        np.arange(0, s_start, dtype=np.int64),
                        sent_orig,
                        np.arange(s_end, right_end, dtype=np.int64),
                        reg_orig,
                        np.arange(s_start, s_end, dtype=np.int64),
                        sent_orig,
                        np.arange(right_end, right_end + rem_tail, dtype=np.int64),
                    ]
                )

            input_ids[b] = seq[:t_len]
            first_pred_pos = suffix_start - 1
            ntp_labels[b, first_pred_pos:] = seq[first_pred_pos + 1 : t_len + 1]
            for h_idx in range(n_aux):
                horizon = h_idx + 2
                end_pos = t_len + 1 - horizon
                if end_pos > first_pred_pos:
                    mtp_labels[b, h_idx, first_pred_pos:end_pos] = seq[
                        first_pred_pos + horizon : end_pos + horizon
                    ]

            if raw_ref_nll is not None and ntp_ref_nll is not None and mtp_ref_nll is not None:
                n_ref, m_ref = _extract_aligned_ref_nll(
                    raw_ref_nll[b], orig_idx, ntp_labels[b], mtp_labels[b], t_len, n_aux
                )
                ntp_ref_nll[b] = n_ref
                mtp_ref_nll[b] = m_ref

        allow_mask = build_prefix_lm_allow_mask(t_len, prefix_len)
        ntp_floor, mtp_floor = (
            _lookup_vocab_floors(vocab_weight_floor, ntp_labels, mtp_labels)
            if vocab_weight_floor is not None
            else (None, None)
        )
        return CollatedBatch(
            mode="prefix_fim",
            input_ids=input_ids,
            ntp_labels=ntp_labels,
            mtp_labels=mtp_labels,
            prefix_len=prefix_len,
            attention_allow_mask=allow_mask,
            ntp_ref_nll=ntp_ref_nll,
            mtp_ref_nll=mtp_ref_nll,
            ntp_weight_floor=ntp_floor,
            mtp_weight_floor=mtp_floor,
        )
