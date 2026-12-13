"""Causal NTP (<reg_0..3> boundary insertion) and Prefix-LM zero-leakage batch collator."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

IGNORE_INDEX = -100


@dataclass(frozen=True)
class CollatedBatch:
    """One collated training step (either Causal NTP or Prefix-LM)."""

    mode: str  # "causal_ntp" or "prefix_lm"
    input_ids: np.ndarray  # [B, T] int64
    ntp_labels: np.ndarray  # [B, T] int64 (-100 masked)
    mtp_labels: np.ndarray  # [B, mtp_k - 1, T] int64 (-100 masked)
    prefix_len: int | None  # None for Causal NTP; P (bidir prefix length) for Prefix-LM
    attention_allow_mask: np.ndarray | None  # None -> is_causal=True; [T, T] bool for Prefix-LM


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
) -> np.ndarray:
    """Insert <reg_0..3> after 2-4 natural clause/sentence boundaries, trimming to seq_len + 1."""
    k_reg = len(reg_ids)
    tokens = raw_seq.tolist()
    if len(tokens) < seq_len + 1:
        raise ValueError(f"Raw sequence length {len(tokens)} < required {seq_len + 1}")

    # Pick candidate boundary positions strictly inside the usable prefix (leaving room for targets).
    usable = seq_len - k_reg * max_insertions - 4
    if usable <= 8 or max_insertions <= 0:
        return np.asarray(tokens[: seq_len + 1], dtype=np.int64)

    candidates = [i for i in range(4, usable) if tokens[i] in boundary_token_ids]
    n_insert = rng.randint(min_insertions, max_insertions)

    chosen: list[int] = []
    if len(candidates) >= n_insert:
        chosen = sorted(rng.sample(candidates, n_insert))
    elif candidates:
        chosen = sorted(candidates)
    else:
        # Fallback: evenly spaced interior positions so <reg> still receives Causal NTP gradient.
        step = max(8, usable // (n_insert + 1))
        chosen = [step * (j + 1) for j in range(n_insert) if step * (j + 1) < usable]

    out: list[int] = []
    chosen_set = set(chosen)
    for idx, tok in enumerate(tokens):
        out.append(tok)
        if idx in chosen_set:
            out.extend(reg_ids)
        if len(out) >= seq_len + 1:
            break
    return np.asarray(out[: seq_len + 1], dtype=np.int64)


class DevelopmentalCollator:
    """Collates uint16/int64 windows into Causal NTP (70-75%) or Prefix-LM (25-30%) batches."""

    def __init__(
        self,
        *,
        seq_len: int = 1024,
        reg_ids: Sequence[int] = (3, 4, 5, 6),
        boundary_token_ids: Sequence[int] = (),
        prefix_lm_prob: float = 0.25,
        mtp_k: int = 4,
        min_reg_insertions: int = 2,
        max_reg_insertions: int = 4,
        seed: int = 42,
    ) -> None:
        if seq_len < 32:
            raise ValueError("seq_len must be >= 32")
        if mtp_k < 1:
            raise ValueError("mtp_k must be >= 1")
        self.seq_len = seq_len
        self.reg_ids = tuple(int(x) for x in reg_ids)
        self.reg_id_set = frozenset(self.reg_ids)
        self.boundary_token_ids = frozenset(int(x) for x in boundary_token_ids)
        self.prefix_lm_prob = prefix_lm_prob
        self.mtp_k = mtp_k
        self.min_reg_insertions = min_reg_insertions
        self.max_reg_insertions = max_reg_insertions
        self._rng = random.Random(seed)

    def collate_batch(self, raw_windows: Sequence[np.ndarray], *, force_mode: str | None = None) -> CollatedBatch:
        """Collate a batch of windows (each length >= seq_len + 1)."""
        if not raw_windows:
            raise ValueError("raw_windows cannot be empty")
        mode = force_mode
        if mode is None:
            mode = "prefix_lm" if self._rng.random() < self.prefix_lm_prob else "causal_ntp"
        if mode == "causal_ntp":
            return self._collate_causal_ntp(raw_windows)
        if mode == "prefix_lm":
            return self._collate_prefix_lm(raw_windows)
        raise ValueError(f"Unknown mode: {mode}")

    def _collate_causal_ntp(self, raw_windows: Sequence[np.ndarray]) -> CollatedBatch:
        bsz = len(raw_windows)
        t_len = self.seq_len
        n_aux = max(0, self.mtp_k - 1)

        input_ids = np.empty((bsz, t_len), dtype=np.int64)
        ntp_labels = np.full((bsz, t_len), IGNORE_INDEX, dtype=np.int64)
        mtp_labels = np.full((bsz, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)

        reg_arr = np.asarray(self.reg_ids, dtype=np.int64)
        non_final_regs = (
            np.asarray(self.reg_ids[:-1], dtype=np.int64) if len(self.reg_ids) > 1 else np.empty(0, dtype=np.int64)
        )

        for b, win in enumerate(raw_windows):
            seq = _insert_causal_reg_tokens(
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
            # Vectorized NTP masking: ignore targets that are <reg_0..3>; <reg_3> predicts next real token.
            ntp_tgt = seq[1 : t_len + 1]
            ntp_labels[b] = np.where(is_reg_seq[1 : t_len + 1], IGNORE_INDEX, ntp_tgt)

            # Vectorized MTP masking: skip non-final <reg_0..2> inputs and any <reg> targets.
            non_final_mask = np.isin(inp, non_final_regs) if non_final_regs.size > 0 else np.zeros(t_len, dtype=bool)
            for h_idx in range(n_aux):
                horizon = h_idx + 2
                valid_len = t_len + 1 - horizon
                if valid_len <= 0:
                    continue
                mtgt = seq[horizon : horizon + valid_len]
                bad = non_final_mask[:valid_len] | is_reg_seq[horizon : horizon + valid_len]
                mtp_labels[b, h_idx, :valid_len] = np.where(bad, IGNORE_INDEX, mtgt)

        return CollatedBatch(
            mode="causal_ntp",
            input_ids=input_ids,
            ntp_labels=ntp_labels,
            mtp_labels=mtp_labels,
            prefix_len=None,
            attention_allow_mask=None,
        )

    def _collate_prefix_lm(self, raw_windows: Sequence[np.ndarray]) -> CollatedBatch:
        bsz = len(raw_windows)
        t_len = self.seq_len
        k_reg = len(self.reg_ids)
        n_aux = max(0, self.mtp_k - 1)

        min_p = min(64, max(8, t_len // 8))
        max_p = max(min_p, t_len - min_p - k_reg)
        prefix_len = self._rng.randint(min_p, max_p)
        suffix_start = prefix_len + k_reg  # first causal suffix token index in seq

        input_ids = np.empty((bsz, t_len), dtype=np.int64)
        ntp_labels = np.full((bsz, t_len), IGNORE_INDEX, dtype=np.int64)
        mtp_labels = np.full((bsz, n_aux, t_len), IGNORE_INDEX, dtype=np.int64)
        reg_arr = np.asarray(self.reg_ids, dtype=np.int64)

        for b, win in enumerate(raw_windows):
            if len(win) < t_len + 1:
                raise ValueError(f"Raw window length {len(win)} < required {t_len + 1}")
            need_suffix = (t_len + 1) - suffix_start
            seq = np.concatenate([win[:prefix_len], reg_arr, win[prefix_len : prefix_len + need_suffix]])
            input_ids[b] = seq[:t_len]
            # Strictly suffix-masked targets: target index t + 1 >= suffix_start (i.e. t >= prefix_len + k_reg - 1).
            first_pred_pos = suffix_start - 1  # position of <reg_3> predicting seq[suffix_start]
            ntp_labels[b, first_pred_pos:] = seq[first_pred_pos + 1 : t_len + 1]
            for h_idx in range(n_aux):
                horizon = h_idx + 2
                end_pos = t_len + 1 - horizon
                if end_pos > first_pred_pos:
                    mtp_labels[b, h_idx, first_pred_pos:end_pos] = seq[
                        first_pred_pos + horizon : end_pos + horizon
                    ]

        allow_mask = build_prefix_lm_allow_mask(t_len, prefix_len)
        return CollatedBatch(
            mode="prefix_lm",
            input_ids=input_ids,
            ntp_labels=ntp_labels,
            mtp_labels=mtp_labels,
            prefix_len=prefix_len,
            attention_allow_mask=allow_mask,
        )
