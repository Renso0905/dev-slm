"""Deduplicated novelty+IDF Token-ID Episodic Store with Hybrid BM25+Symbol, Dense, and Sleep Retrieval."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.tokenizer import CAPS_TOKEN, ONSET_MARKER, DevelopmentalTokenizer
from dev_slm.tokenizer.pretokenizer import PROTECTED_RELATIONAL_SYMBOLS

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# Keep protected relational symbols, hyphenated compounds (double-u, pull-out), and alpha words intact.
_INDEX_TERM_RE = re.compile(
    r"("
    + "|".join(re.escape(s) for s in PROTECTED_RELATIONAL_SYMBOLS)
    + r"|[A-Za-z]+(?:-[A-Za-z]+)+|[A-Za-z]+)"
)
_SYMBOL_SET: frozenset[str] = frozenset(PROTECTED_RELATIONAL_SYMBOLS)
_ALPHA_RE = re.compile(r"[A-Za-z]+")
_QUERY_HEADER_RE = re.compile(
    r"\b(?:TASK|FRAME|RELATION|SAMPLE|PREMISE|PREMISES|ARRAY|ANSWER|CUE|PROMPT|QUESTION|PASSAGE|TOPIC|CHOICES|OPTIONS):",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "you",
        "your",
        "we",
        "they",
        "he",
        "she",
        "his",
        "her",
        "their",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "not",
        "but",
        "so",
        "if",
        "then",
        "than",
        "means",
        "same",
        "comes",
        "very",
        "just",
        "about",
        "into",
        "out",
        "up",
        "down",
    }
)
# Relation verbs and prompt boilerplate excluded when selecting novel hop bridge entities.
_BRIDGE_STOP_TERMS: frozenset[str] = _STOPWORDS | frozenset(
    {
        "bigger",
        "smaller",
        "faster",
        "slower",
        "opposite",
        "contains",
        "inside",
        "before",
        "after",
        "letter",
        "uppercase",
        "lowercase",
        "spoken",
        "name",
        "matches",
        "written",
        "belongs",
        "category",
        "group",
        "together",
        "other",
        "task",
        "frame",
        "relation",
        "sample",
        "array",
        "answer",
        "cue",
        "passage",
        "find",
        "which",
        "what",
        "who",
        "where",
        "one",
        "two",
        "three",
        "said",
        "once",
        "upon",
        "time",
        "day",
        "little",
        "big",
        "old",
        "new",
        "good",
        "happy",
        "sad",
        "also",
        "many",
        "most",
        "some",
        "all",
    }
)

# All 175 node words across the 53 held-out entailment-lab chains: NEVER bridged during Sleep replay.
HELD_OUT_CHAIN_NODE_WORDS: frozenset[str] = frozenset(
    w.lower()
    for ch in HELD_OUT_CHAIN_SPECS
    for node in ch.nodes
    for w in _ALPHA_RE.findall(node)
)


def extract_index_terms(text: str, *, drop_stopwords: bool = True) -> tuple[str, ...]:
    """Extract normalized whole words, hyphenated compounds, and all 10 relational symbols."""
    cleaned = _QUERY_HEADER_RE.sub(" ", text)
    terms: list[str] = []
    for raw in _INDEX_TERM_RE.findall(cleaned):
        if raw in _SYMBOL_SET:
            terms.append(raw)
        else:
            low = raw.lower()
            if drop_stopwords and low in _STOPWORDS and len(low) > 1:
                continue
            terms.append(low)
    return tuple(terms)


def _is_word_boundary_token(tok_str: str | None, prev_tok_str: str | None = None) -> bool:
    """Return True if a token piece cleanly begins a word/delimiter rather than continuing mid-word or after <caps>."""
    if not tok_str:
        return False
    # Never cut right after <caps>, which belongs to the immediately following lowercase word piece.
    if prev_tok_str == CAPS_TOKEN:
        return False
    if tok_str == CAPS_TOKEN or tok_str.startswith(ONSET_MARKER):
        return True
    ch = tok_str[0]
    return not ch.isalnum()


def segment_text_to_episodes(
    text: str,
    tokenizer: DevelopmentalTokenizer,
    *,
    min_tokens: int = 4,
    max_tokens: int = 24,
    split_long_sentences: bool = True,
) -> list[tuple[str, tuple[int, ...]]]:
    """Split text at natural sentence/clause boundaries into 4-24 token atomic episodes.

    Never slices through the middle of a multi-subword word: long sentences split strictly
    on word-onset/punctuation boundaries (or are skipped when `split_long_sentences=False`).
    """
    episodes: list[tuple[str, tuple[int, ...]]] = []
    for sent in _SENTENCE_SPLIT_RE.split(text):
        cleaned = sent.strip()
        if not cleaned:
            continue
        ids = tokenizer.encode(cleaned)
        if len(ids) < min_tokens:
            continue
        if len(ids) <= max_tokens:
            episodes.append((cleaned, tuple(ids)))
        elif split_long_sentences:
            n_ids = len(ids)
            start = 0
            while start < n_ids:
                end = min(n_ids, start + max_tokens)
                if end < n_ids:
                    # Walk backward to a clean word-onset/punctuation boundary so we never chop mid-word or <caps>.
                    min_cut = start + 1
                    cut = end
                    while cut > min_cut and not _is_word_boundary_token(
                        tokenizer.id_to_token(ids[cut]),
                        tokenizer.id_to_token(ids[cut - 1]),
                    ):
                        cut -= 1
                    if cut >= min_cut and _is_word_boundary_token(
                        tokenizer.id_to_token(ids[cut]),
                        tokenizer.id_to_token(ids[cut - 1]),
                    ):
                        end = cut
                chunk = ids[start:end]
                if len(chunk) >= min_tokens:
                    decoded = tokenizer.decode(chunk, skip_special_tokens=True).strip()
                    if decoded:
                        episodes.append((decoded, tuple(chunk)))
                if end <= start:
                    break
                start = end
    return episodes


@dataclass
class EpisodeRecord:
    episode_id: int
    token_ids: tuple[int, ...]
    text: str
    terms: tuple[str, ...]
    term_counts: dict[str, int]
    first_read_surprise: float
    doc_id: int | None = None
    pinned: bool = False


class TokenIdEpisodicStore:
    """Deduplicated novelty+IDF Token-ID store with hybrid BM25+Symbol, dense, and Sleep lookup."""

    def __init__(
        self,
        *,
        max_episodes: int = 262_144,
        key_dim: int = 128,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.max_episodes = max_episodes
        self.key_dim = key_dim
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self._records: dict[int, EpisodeRecord] = {}
        self._token_to_id: dict[tuple[int, ...], int] = {}
        self._postings: dict[str, set[int]] = {}
        self._dense_keys: dict[int, np.ndarray] = {}
        # 4-gram head index makes self-window exclusion ~50x faster than 2-gram on 262k stores;
        # short (<4 tok) episodes use the fallback bigram index.
        self._head_4gram_to_eids: dict[tuple[int, int, int, int], set[int]] = {}
        self._short_bigram_to_eids: dict[tuple[int, int], set[int]] = {}
        self._ep_u32_bytes: dict[int, bytes] = {}
        # O(1) tracking of evictable (non-pinned) episode IDs for fast eviction sampling.
        self._unpinned_ids: list[int] = []
        self._unpinned_pos: dict[int, int] = {}

        self._total_term_len = 0
        self._next_id = 0
        self._rng = random.Random(42)

        self._dirty_sparse = True
        self._sleep_eligible_cache = None
        self._term_to_col: dict[str, int] = {}
        self._term_idf: dict[str, float] = {}
        self._row_to_eid: list[int] = []
        self._eid_to_row: dict[int, int] = {}
        self._bm25_csr_t: sparse.csr_matrix | None = None
        self._eid_top_bridge: dict[int, tuple[str, ...]] = {}

        self._dirty_dense = True
        self._dense_eids: list[int] = []
        self._eid_to_dense_row: dict[int, int] = {}
        self._dense_mat_f32: np.ndarray | None = None
        self._sleep_eligible_cache: tuple[int, list[str]] | None = None
        self._sleep_lfilter: ZeroLeakageParaphraseFilter | None = None

    def __len__(self) -> int:
        return len(self._records)

    def get(self, episode_id: int) -> EpisodeRecord:
        return self._records[episode_id]

    def all_episode_ids(self) -> list[int]:
        return list(self._records.keys())

    @property
    def num_dense_keys(self) -> int:
        return len(self._dense_keys)

    def _idf(self, term: str) -> float:
        n_docs = len(self._records)
        df = len(self._postings.get(term, ()))
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0) if n_docs > 0 else 0.0

    def _retention_score(self, rec: EpisodeRecord) -> float:
        if not rec.terms:
            return rec.first_read_surprise
        mean_idf = sum(self._idf(t) for t in rec.term_counts) / float(len(rec.term_counts))
        return rec.first_read_surprise * max(0.1, mean_idf)

    def _remove_unpinned_id(self, eid: int) -> None:
        pos = self._unpinned_pos.pop(eid, None)
        if pos is None:
            return
        last_eid = self._unpinned_ids.pop()
        if pos < len(self._unpinned_ids):
            self._unpinned_ids[pos] = last_eid
            self._unpinned_pos[last_eid] = pos

    def _evict_lowest(self, sample_k: int = 64) -> None:
        if not self._unpinned_ids:
            return
        if len(self._unpinned_ids) <= sample_k:
            candidates = list(self._unpinned_ids)
        else:
            candidates = self._rng.sample(self._unpinned_ids, sample_k)
        victim_id = min(candidates, key=lambda eid: self._retention_score(self._records[eid]))
        rec = self._records.pop(victim_id)
        self._remove_unpinned_id(victim_id)
        self._token_to_id.pop(rec.token_ids, None)
        self._ep_u32_bytes.pop(victim_id, None)
        if self._dense_keys.pop(victim_id, None) is not None:
            self._dirty_dense = True
        if len(rec.token_ids) >= 4:
            fg = (rec.token_ids[0], rec.token_ids[1], rec.token_ids[2], rec.token_ids[3])
            fg_bucket = self._head_4gram_to_eids.get(fg)
            if fg_bucket is not None:
                fg_bucket.discard(victim_id)
                if not fg_bucket:
                    del self._head_4gram_to_eids[fg]
        elif len(rec.token_ids) >= 2:
            bg = (rec.token_ids[0], rec.token_ids[1])
            bg_bucket = self._short_bigram_to_eids.get(bg)
            if bg_bucket is not None:
                bg_bucket.discard(victim_id)
                if not bg_bucket:
                    del self._short_bigram_to_eids[bg]
        self._total_term_len -= len(rec.terms)
        self._dirty_sparse = True
        self._sleep_eligible_cache = None
        for term in rec.term_counts:
            bucket = self._postings.get(term)
            if bucket is not None:
                bucket.discard(victim_id)
                if not bucket:
                    del self._postings[term]

    def add_episode(
        self,
        text: str,
        token_ids: Sequence[int],
        *,
        surprise: float = 1.0,
        dense_key: np.ndarray | None = None,
        doc_id: int | None = None,
        pinned: bool = False,
    ) -> int:
        """Insert episode with canonical token-ID deduplication, optional pinning, & novelty+IDF eviction."""
        tok_tuple = tuple(int(t) for t in token_ids)
        existing_id = self._token_to_id.get(tok_tuple)
        if existing_id is not None:
            rec = self._records[existing_id]
            if surprise > rec.first_read_surprise:
                rec.first_read_surprise = surprise
            if pinned and not rec.pinned:
                rec.pinned = True
                self._remove_unpinned_id(existing_id)
            if doc_id is not None and rec.doc_id is None:
                rec.doc_id = doc_id
            if dense_key is not None:
                self.set_dense_key(existing_id, dense_key)
            return existing_id

        if len(self._records) >= self.max_episodes and self._unpinned_ids:
            self._evict_lowest()

        eid = self._next_id
        self._next_id += 1
        terms = extract_index_terms(text, drop_stopwords=True)
        term_counts = dict(Counter(terms))
        rec = EpisodeRecord(
            episode_id=eid,
            token_ids=tok_tuple,
            text=text,
            terms=terms,
            term_counts=term_counts,
            first_read_surprise=max(1e-3, float(surprise)),
            doc_id=doc_id,
            pinned=bool(pinned),
        )
        self._records[eid] = rec
        self._token_to_id[tok_tuple] = eid
        if not rec.pinned:
            self._unpinned_pos[eid] = len(self._unpinned_ids)
            self._unpinned_ids.append(eid)
        if len(tok_tuple) >= 4:
            self._head_4gram_to_eids.setdefault(
                (tok_tuple[0], tok_tuple[1], tok_tuple[2], tok_tuple[3]), set()
            ).add(eid)
        elif len(tok_tuple) >= 2:
            self._short_bigram_to_eids.setdefault((tok_tuple[0], tok_tuple[1]), set()).add(eid)
        self._total_term_len += len(terms)
        self._dirty_sparse = True
        self._sleep_eligible_cache = None
        for term in term_counts:
            self._postings.setdefault(term, set()).add(eid)
        if dense_key is not None:
            self.set_dense_key(eid, dense_key)
        return eid

    def find_contained_episode_ids(self, token_seq: Sequence[int]) -> set[int]:
        """Return all stored episode IDs whose exact token_ids occur contiguously inside token_seq.

        Enables exact self-window exclusion during training even when episodes lack doc_id metadata.
        Uses a 4-gram head index for standard (>=4 tok) episodes so lookup stays O(T) even at 262k episodes.
        """
        n = len(token_seq)
        if n < 2 or (not self._head_4gram_to_eids and not self._short_bigram_to_eids):
            return set()
        seq_tuple = token_seq if isinstance(token_seq, tuple) else tuple(int(t) for t in token_seq)
        found: set[int] = set()
        records = self._records

        fg_map = self._head_4gram_to_eids
        if fg_map and n >= 4:
            for i in range(n - 3):
                cands = fg_map.get((seq_tuple[i], seq_tuple[i + 1], seq_tuple[i + 2], seq_tuple[i + 3]))
                if not cands:
                    continue
                for eid in cands:
                    if eid in found:
                        continue
                    toks = records[eid].token_ids
                    ep_len = len(toks)
                    if i + ep_len <= n and seq_tuple[i : i + ep_len] == toks:
                        found.add(eid)

        bg_map = self._short_bigram_to_eids
        if bg_map:
            for i in range(n - 1):
                cands = bg_map.get((seq_tuple[i], seq_tuple[i + 1]))
                if not cands:
                    continue
                for eid in cands:
                    if eid in found:
                        continue
                    toks = records[eid].token_ids
                    ep_len = len(toks)
                    if i + ep_len <= n and seq_tuple[i : i + ep_len] == toks:
                        found.add(eid)
        return found

    def _is_episode_contained_in_u32_bytes(self, eid: int, win_bytes: bytes) -> bool:
        """Exact C-speed containment check on 4-byte-aligned uint32 token window bytes."""
        ep_b = self._ep_u32_bytes.get(eid)
        if ep_b is None:
            rec = self._records.get(eid)
            if rec is None or not rec.token_ids:
                return False
            ep_b = np.asarray(rec.token_ids, dtype=np.uint32).tobytes()
            self._ep_u32_bytes[eid] = ep_b
        if len(ep_b) > len(win_bytes):
            return False
        pos = win_bytes.find(ep_b)
        while pos != -1:
            if (pos & 3) == 0:
                return True
            pos = win_bytes.find(ep_b, pos + 1)
        return False

    def _ensure_sparse_index(self) -> None:
        """Build cached scipy.sparse BM25 matrix [V_terms, N_episodes] and bridge-term cache once."""
        if not self._dirty_sparse and self._bm25_csr_t is not None:
            return
        self._row_to_eid = list(self._records.keys())
        self._eid_to_row = {eid: idx for idx, eid in enumerate(self._row_to_eid)}
        self._term_to_col = {term: col for col, term in enumerate(self._postings.keys())}
        n_docs = len(self._row_to_eid)
        n_terms = len(self._term_to_col)
        if n_docs == 0 or n_terms == 0:
            self._bm25_csr_t = sparse.csr_matrix((0, 0), dtype=np.float32)
            self._eid_top_bridge = {}
            self._dirty_sparse = False
            return

        avgdl = max(1.0, self._total_term_len / float(n_docs))
        idfs = {term: self._idf(term) for term in self._term_to_col}
        self._term_idf = idfs

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        bridge_map: dict[int, tuple[str, ...]] = {}

        for doc_row, eid in enumerate(self._row_to_eid):
            rec = self._records[eid]
            dl = max(1, len(rec.terms))
            norm_len = self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / avgdl))
            bridge_terms: list[str] = []
            for term, tf in rec.term_counts.items():
                col = self._term_to_col.get(term)
                if col is None:
                    continue
                weight = idfs[term] * (tf * (self.bm25_k1 + 1.0) / (tf + norm_len))
                rows.append(col)
                cols.append(doc_row)
                vals.append(weight)
                if term not in _BRIDGE_STOP_TERMS:
                    bridge_terms.append(term)
            bridge_terms.sort(key=lambda t: idfs.get(t, 0.0), reverse=True)
            bridge_map[eid] = tuple(bridge_terms[:3])

        self._bm25_csr_t = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_terms, n_docs),
        )
        self._eid_top_bridge = bridge_map
        self._dirty_sparse = False

    def _ensure_dense_matrix(self) -> tuple[list[int], dict[int, int], np.ndarray]:
        """Build cached normalized float32 dense key matrix [N_dense, key_dim]."""
        if not self._dirty_dense and self._dense_mat_f32 is not None:
            return self._dense_eids, self._eid_to_dense_row, self._dense_mat_f32
        self._dense_eids = sorted(self._dense_keys.keys())
        self._eid_to_dense_row = {eid: idx for idx, eid in enumerate(self._dense_eids)}
        if not self._dense_eids:
            self._dense_mat_f32 = np.zeros((0, self.key_dim), dtype=np.float32)
        else:
            self._dense_mat_f32 = np.stack(
                [self._dense_keys[eid].astype(np.float32) for eid in self._dense_eids],
                axis=0,
            )
        self._dirty_dense = False
        return self._dense_eids, self._eid_to_dense_row, self._dense_mat_f32

    def retrieve_batch(
        self,
        query_texts: Sequence[str],
        *,
        top_k: int = 4,
        dense_queries: np.ndarray | None = None,
        bm25_weight: float = 0.7,
        exclude_episode_ids_per_query: Sequence[set[int] | frozenset[int]] | None = None,
        exclude_windows_per_query: Sequence[bytes | None] | None = None,
        max_query_terms: int | None = None,
        min_bm25_score: float = 0.0,
    ) -> list[list[int]]:
        """Vectorized hybrid sparse BM25 + dense cosine retrieval with per-query exclusion."""
        n_q = len(query_texts)
        if n_q == 0 or not self._records or top_k <= 0:
            return [[] for _ in range(n_q)]
        if exclude_episode_ids_per_query is not None and len(exclude_episode_ids_per_query) != n_q:
            raise ValueError("exclude_episode_ids_per_query length must match query_texts length")
        if exclude_windows_per_query is not None and len(exclude_windows_per_query) != n_q:
            raise ValueError("exclude_windows_per_query length must match query_texts length")

        self._ensure_sparse_index()
        assert self._bm25_csr_t is not None

        has_sparse = self._bm25_csr_t.shape[0] > 0 and self._bm25_csr_t.shape[1] > 0
        has_dense = dense_queries is not None and bool(self._dense_keys)
        if not has_sparse and not has_dense:
            return [[] for _ in range(n_q)]

        scores_csr: sparse.csr_matrix | None = None
        if has_sparse:
            term_to_col = self._term_to_col
            term_idf = self._term_idf
            q_rows: list[int] = []
            q_cols: list[int] = []
            q_vals: list[float] = []
            for q_idx, text in enumerate(query_texts):
                if not text:
                    continue
                q_tf = Counter(t for t in extract_index_terms(text, drop_stopwords=True) if t in term_to_col)
                if not q_tf:
                    continue
                terms = list(q_tf.keys())
                if max_query_terms is not None and len(terms) > max_query_terms:
                    terms.sort(key=lambda t: term_idf.get(t, 0.0), reverse=True)
                    terms = terms[:max_query_terms]
                for term in terms:
                    q_rows.append(q_idx)
                    q_cols.append(term_to_col[term])
                    q_vals.append(float(min(3, q_tf[term])))
            if q_rows:
                q_mat = sparse.csr_matrix(
                    (
                        np.asarray(q_vals, dtype=np.float32),
                        (np.asarray(q_rows, dtype=np.int32), np.asarray(q_cols, dtype=np.int32)),
                    ),
                    shape=(n_q, self._bm25_csr_t.shape[0]),
                )
                scores_csr = (q_mat @ self._bm25_csr_t).tocsr()

        # Fast path: pure sparse BM25 (no dense queries or store has no dense keys yet).
        # Partition BEFORE exclusion: top_k unexcluded winners are guaranteed inside top-(top_k + |excl|).
        if not has_dense:
            if scores_csr is None:
                return [[] for _ in range(n_q)]
            indptr = scores_csr.indptr
            indices = scores_csr.indices
            data = scores_csr.data
            row_to_eid = self._row_to_eid
            results: list[list[int]] = []
            for q_idx in range(n_q):
                s, e = indptr[q_idx], indptr[q_idx + 1]
                if s == e:
                    results.append([])
                    continue
                row_idx = indices[s:e]
                row_val = data[s:e]
                excl = exclude_episode_ids_per_query[q_idx] if exclude_episode_ids_per_query is not None else None
                win_b = exclude_windows_per_query[q_idx] if exclude_windows_per_query is not None else None
                n_excl = len(excl) if excl else 0
                extra_slack = 24 if win_b is not None else 0
                need_k = top_k + n_excl + extra_slack
                if len(row_val) > need_k:
                    part = np.argpartition(-row_val, need_k - 1)[:need_k]
                    order = part[np.argsort(-row_val[part])]
                    partitioned = True
                else:
                    order = np.argsort(-row_val)
                    partitioned = False
                picked: list[int] = []
                hit_floor = False
                for pos in order.tolist():
                    val_f = float(row_val[pos])
                    if val_f < min_bm25_score:
                        hit_floor = True
                        break
                    eid = row_to_eid[int(row_idx[pos])]
                    if excl and eid in excl:
                        continue
                    if win_b is not None and self._is_episode_contained_in_u32_bytes(eid, win_b):
                        continue
                    picked.append(eid)
                    if len(picked) >= top_k:
                        break
                # Exact fallback if >extra_slack top hits were self-contained inside win_b.
                if partitioned and len(picked) < top_k and not hit_floor:
                    picked.clear()
                    for pos in np.argsort(-row_val).tolist():
                        val_f = float(row_val[pos])
                        if val_f < min_bm25_score:
                            break
                        eid = row_to_eid[int(row_idx[pos])]
                        if excl and eid in excl:
                            continue
                        if win_b is not None and self._is_episode_contained_in_u32_bytes(eid, win_b):
                            continue
                        picked.append(eid)
                        if len(picked) >= top_k:
                            break
                results.append(picked)
            return results

        # Hybrid path: combine normalized BM25 scores with vectorized dense cosine similarity.
        assert dense_queries is not None
        q_dense = np.asarray(dense_queries, dtype=np.float32)
        if q_dense.ndim != 2 or q_dense.shape[0] != n_q or q_dense.shape[1] != self.key_dim:
            raise ValueError(f"Expected dense_queries shape ({n_q}, {self.key_dim}), got {tuple(q_dense.shape)}")
        q_norms = np.maximum(np.linalg.norm(q_dense, axis=1, keepdims=True), 1e-8)
        q_dense_norm = q_dense / q_norms

        dense_eids, eid_to_drow, dense_mat = self._ensure_dense_matrix()
        n_dense = len(dense_eids)
        dense_w = 1.0 - bm25_weight
        row_to_eid = self._row_to_eid

        # Compute chunked dense top-K candidates so memory stays bounded even at 262k episodes.
        base_dense_cand_k = max(top_k * 4, 32)
        q_chunk = 16
        results = [[] for _ in range(n_q)]

        for c_start in range(0, n_q, q_chunk):
            c_end = min(n_q, c_start + q_chunk)
            sims_block = q_dense_norm[c_start:c_end] @ dense_mat.T  # [qc, N_dense]
            for local_i, q_idx in enumerate(range(c_start, c_end)):
                excl = (
                    exclude_episode_ids_per_query[q_idx]
                    if exclude_episode_ids_per_query is not None
                    else frozenset()
                )
                win_b = exclude_windows_per_query[q_idx] if exclude_windows_per_query is not None else None
                n_excl = len(excl)
                sim_row = sims_block[local_i]

                bm25_map: dict[int, float] = {}
                if scores_csr is not None:
                    s, e = scores_csr.indptr[q_idx], scores_csr.indptr[q_idx + 1]
                    if s < e:
                        r_idx = scores_csr.indices[s:e]
                        r_val = scores_csr.data[s:e]
                        take_b = min(len(r_val), max(top_k * 8, 64) + n_excl + (24 if win_b is not None else 0))
                        if len(r_val) > take_b:
                            part = np.argpartition(-r_val, take_b - 1)[:take_b]
                            r_idx = r_idx[part]
                            r_val = r_val[part]
                        for col_i, val_f in zip(r_idx.tolist(), r_val.tolist(), strict=True):
                            if val_f < min_bm25_score:
                                continue
                            eid = row_to_eid[col_i]
                            if eid in excl:
                                continue
                            if win_b is not None and self._is_episode_contained_in_u32_bytes(eid, win_b):
                                continue
                            bm25_map[eid] = float(val_f)

                # Enforce min_bm25_score parity with pure-sparse mode when a BM25 floor is active.
                if min_bm25_score > 0.0 and not bm25_map:
                    results[q_idx] = []
                    continue

                cand_eids: set[int] = set(bm25_map.keys())
                dense_cand_k = min(n_dense, base_dense_cand_k + n_excl + (16 if win_b is not None else 0))
                if n_dense <= dense_cand_k:
                    top_d_rows = np.arange(n_dense)
                else:
                    top_d_rows = np.argpartition(-sim_row, dense_cand_k - 1)[:dense_cand_k]
                for d_row in top_d_rows.tolist():
                    eid = dense_eids[d_row]
                    if eid in excl:
                        continue
                    if win_b is not None and self._is_episode_contained_in_u32_bytes(eid, win_b):
                        continue
                    cand_eids.add(eid)

                if not cand_eids:
                    results[q_idx] = []
                    continue

                max_bm25 = max(bm25_map.values(), default=1.0)
                norm_bm25 = max(max_bm25, 1e-6)
                ranked = sorted(
                    cand_eids,
                    key=lambda eid: (
                        bm25_weight * (bm25_map.get(eid, 0.0) / norm_bm25)
                        + dense_w * (float(sim_row[eid_to_drow[eid]]) if eid in eid_to_drow else 0.0),
                        -eid,
                    ),
                    reverse=True,
                )
                results[q_idx] = ranked[:top_k]

        return results

    def retrieve_two_hop_batch(
        self,
        query_texts: Sequence[str],
        *,
        hop1_k: int = 4,
        hop2_k: int = 4,
        dense_queries: np.ndarray | None = None,
        bm25_weight: float = 0.7,
        exclude_episode_ids_per_query: Sequence[set[int] | frozenset[int]] | None = None,
        exclude_windows_per_query: Sequence[bytes | None] | None = None,
        max_query_terms: int | None = None,
        min_bm25_score: float = 0.0,
    ) -> list[list[int]]:
        """Batch 2-hop hybrid BM25+dense retrieval: hop1 + precomputed IDF bridge terms -> hop2."""
        hop1_lists = self.retrieve_batch(
            query_texts,
            top_k=hop1_k,
            dense_queries=dense_queries,
            bm25_weight=bm25_weight,
            exclude_episode_ids_per_query=exclude_episode_ids_per_query,
            exclude_windows_per_query=exclude_windows_per_query,
            max_query_terms=max_query_terms,
            min_bm25_score=min_bm25_score,
        )
        if hop2_k <= 0 or not self._records:
            return hop1_lists

        hop2_queries: list[str] = []
        hop2_excl: list[set[int]] = []
        for q_idx, (q_text, h1) in enumerate(zip(query_texts, hop1_lists, strict=True)):
            base_excl = (
                set(exclude_episode_ids_per_query[q_idx]) if exclude_episode_ids_per_query is not None else set()
            )
            base_excl.update(h1)
            hop2_excl.append(base_excl)
            if not h1:
                hop2_queries.append("")
                continue
            orig = set(extract_index_terms(q_text, drop_stopwords=True))
            bridges: list[str] = []
            for eid in h1[:2]:
                for term in self._eid_top_bridge.get(eid, ()):
                    if term not in orig:
                        bridges.append(term)
            hop2_queries.append(" ".join(bridges[:4]))

        # Only run hop-2 retrieval for queries with non-empty bridge terms (prevents dense fallback on empty hop-1).
        active_h2 = [i for i, q in enumerate(hop2_queries) if q]
        hop2_lists: list[list[int]] = [[] for _ in range(len(query_texts))]
        if active_h2:
            sub_queries = [hop2_queries[i] for i in active_h2]
            sub_excl = [hop2_excl[i] for i in active_h2]
            sub_win = (
                [exclude_windows_per_query[i] for i in active_h2]
                if exclude_windows_per_query is not None
                else None
            )
            sub_dense = (
                np.asarray(dense_queries, dtype=np.float32)[active_h2]
                if dense_queries is not None
                else None
            )
            sub_res = self.retrieve_batch(
                sub_queries,
                top_k=hop2_k,
                dense_queries=sub_dense,
                bm25_weight=bm25_weight,
                exclude_episode_ids_per_query=sub_excl,
                exclude_windows_per_query=sub_win,
                max_query_terms=max_query_terms,
                min_bm25_score=min_bm25_score,
            )
            for idx, res in zip(active_h2, sub_res, strict=True):
                hop2_lists[idx] = res
        merged: list[list[int]] = []
        for h1, h2 in zip(hop1_lists, hop2_lists, strict=True):
            seen = set(h1)
            extra = [eid for eid in h2 if eid not in seen][:hop2_k]
            merged.append([*h1, *extra])
        return merged

    def ingest_texts(
        self,
        texts: Iterable[str],
        tokenizer: DevelopmentalTokenizer,
        *,
        min_tokens: int = 4,
        max_tokens: int = 24,
        base_surprise: float = 1.0,
        pinned: bool = False,
        start_doc_id: int = 0,
    ) -> int:
        """Segment and index a corpus of texts into the deduplicated store."""
        added = 0
        for offset, text in enumerate(texts):
            doc_idx = start_doc_id + offset
            for sent, tok_ids in segment_text_to_episodes(
                text, tokenizer, min_tokens=min_tokens, max_tokens=max_tokens
            ):
                before = len(self._records)
                self.add_episode(sent, tok_ids, surprise=base_surprise, doc_id=doc_idx, pinned=pinned)
                if len(self._records) > before:
                    added += 1
        return added

    def set_dense_key(self, episode_id: int, key: np.ndarray) -> None:
        vec = np.asarray(key, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.key_dim:
            raise ValueError(f"Expected dense key dim {self.key_dim}, got {vec.shape[0]}")
        norm = float(np.linalg.norm(vec))
        self._dense_keys[episode_id] = (vec / max(norm, 1e-8)).astype(np.float16)
        self._dirty_dense = True

    def retrieve(
        self,
        query_text: str,
        *,
        dense_query: np.ndarray | None = None,
        top_k: int = 4,
        bm25_weight: float = 0.7,
        exclude_doc_id: int | None = None,
        exclude_episode_ids: frozenset[int] | set[int] = frozenset(),
        min_bm25_score: float = 0.0,
    ) -> list[int]:
        """Hybrid BM25+Symbol and dense cosine retrieval returning up to top_k episode IDs."""
        if not self._records or top_k <= 0:
            return []

        q_terms = extract_index_terms(query_text, drop_stopwords=True)

        # Fast C-level scipy.sparse path when no doc_id filter is needed (10-100x faster on 262k stores).
        if exclude_doc_id is None:
            self._ensure_sparse_index()
            assert self._bm25_csr_t is not None
            bm25_scores: dict[int, float] = {}
            if q_terms and self._bm25_csr_t.shape[0] > 0 and self._bm25_csr_t.shape[1] > 0:
                q_tf = Counter(t for t in q_terms if t in self._term_to_col)
                if q_tf:
                    q_cols = [self._term_to_col[t] for t in q_tf]
                    q_vals = [float(min(3, q_tf[t])) for t in q_tf]
                    q_mat = sparse.csr_matrix(
                        (
                            np.asarray(q_vals, dtype=np.float32),
                            (np.zeros(len(q_cols), dtype=np.int32), np.asarray(q_cols, dtype=np.int32)),
                        ),
                        shape=(1, self._bm25_csr_t.shape[0]),
                    )
                    scores_csr = (q_mat @ self._bm25_csr_t).tocsr()
                    r_idx = scores_csr.indices
                    r_val = scores_csr.data
                    take_b = min(len(r_val), max(top_k * 16, 128) + len(exclude_episode_ids))
                    if len(r_val) > take_b:
                        part = np.argpartition(-r_val, take_b - 1)[:take_b]
                        r_idx = r_idx[part]
                        r_val = r_val[part]
                    row_to_eid = self._row_to_eid
                    for col_i, val_f in zip(r_idx.tolist(), r_val.tolist(), strict=True):
                        if val_f < min_bm25_score:
                            continue
                        eid = row_to_eid[col_i]
                        if eid not in exclude_episode_ids:
                            bm25_scores[eid] = float(val_f)
        else:
            avgdl = max(1.0, self._total_term_len / float(len(self._records)))
            bm25_scores = {}
            q_tf_all = Counter(q_terms)
            for term, q_cnt in q_tf_all.items():
                posting = self._postings.get(term)
                if not posting:
                    continue
                q_w = float(min(3, q_cnt))
                idf = self._idf(term)
                for eid in posting:
                    if eid in exclude_episode_ids:
                        continue
                    rec = self._records[eid]
                    if rec.doc_id == exclude_doc_id:
                        continue
                    tf = rec.term_counts[term]
                    dl = max(1, len(rec.terms))
                    denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / avgdl))
                    bm25_scores[eid] = bm25_scores.get(eid, 0.0) + q_w * idf * (tf * (self.bm25_k1 + 1.0) / denom)
            if min_bm25_score > 0.0:
                bm25_scores = {eid: sc for eid, sc in bm25_scores.items() if sc >= min_bm25_score}

        if min_bm25_score > 0.0 and not bm25_scores:
            return []

        candidates: set[int] = set(bm25_scores.keys())
        dense_scores: dict[int, float] = {}
        if dense_query is not None and self._dense_keys:
            q_vec = np.asarray(dense_query, dtype=np.float32).reshape(-1)
            q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
            dense_eids, eid_to_drow, dense_mat = self._ensure_dense_matrix()
            if len(candidates) >= top_k * 4 and dense_mat.shape[0] > 0:
                c_eids = [eid for eid in candidates if eid in eid_to_drow]
                if c_eids:
                    rows = [eid_to_drow[eid] for eid in c_eids]
                    sims = dense_mat[rows] @ q_vec
                    for eid, score in zip(c_eids, sims.tolist(), strict=True):
                        dense_scores[eid] = float(score)
            elif dense_mat.shape[0] > 0:
                sims = dense_mat @ q_vec
                cand_k = min(len(dense_eids), max(top_k * 4, 32))
                top_rows = (
                    np.argpartition(-sims, cand_k - 1)[:cand_k]
                    if len(dense_eids) > cand_k
                    else np.arange(len(dense_eids))
                )
                for d_row in top_rows.tolist():
                    eid = dense_eids[d_row]
                    if eid in exclude_episode_ids:
                        continue
                    rec = self._records[eid]
                    if exclude_doc_id is not None and rec.doc_id == exclude_doc_id:
                        continue
                    dense_scores[eid] = float(sims[d_row])
                    candidates.add(eid)
                for eid in list(candidates):
                    if eid not in dense_scores and eid in eid_to_drow:
                        dense_scores[eid] = float(sims[eid_to_drow[eid]])

        if not candidates:
            return []

        max_bm25 = max(bm25_scores.values(), default=1.0)
        norm_bm25 = max(max_bm25, 1e-6)
        dense_w = (1.0 - bm25_weight) if dense_scores else 0.0

        ranked = sorted(
            candidates,
            key=lambda eid: (
                bm25_weight * (bm25_scores.get(eid, 0.0) / norm_bm25) + dense_w * dense_scores.get(eid, 0.0),
                -eid,
            ),
            reverse=True,
        )
        return ranked[:top_k]

    def retrieve_two_hop_pool(
        self,
        query_text: str,
        *,
        dense_query: np.ndarray | None = None,
        hop1_k: int = 4,
        hop2_k: int = 4,
        bm25_weight: float = 0.7,
        exclude_doc_id: int | None = None,
        exclude_episode_ids: frozenset[int] | set[int] = frozenset(),
        min_bm25_score: float = 0.0,
    ) -> list[int]:
        """Pre-fetch up to hop1_k + hop2_k (<= 8) episodes: 1-hop hits + 2-hop IDF bridge hits."""
        hop1 = self.retrieve(
            query_text,
            dense_query=dense_query,
            top_k=hop1_k,
            bm25_weight=bm25_weight,
            exclude_doc_id=exclude_doc_id,
            exclude_episode_ids=exclude_episode_ids,
            min_bm25_score=min_bm25_score,
        )
        if not hop1 or hop2_k <= 0:
            return hop1

        orig_terms = set(extract_index_terms(query_text, drop_stopwords=True))
        bridge_candidates: set[str] = set()
        for eid in hop1[:2]:
            for term in self._records[eid].term_counts:
                if term not in orig_terms and term not in _BRIDGE_STOP_TERMS:
                    bridge_candidates.add(term)

        if not bridge_candidates:
            return hop1

        top_bridge = sorted(bridge_candidates, key=self._idf, reverse=True)[:4]
        hop2_exclude = set(exclude_episode_ids) | set(hop1)
        hop2 = self.retrieve(
            " ".join(top_bridge),
            dense_query=dense_query,
            top_k=hop2_k,
            bm25_weight=bm25_weight,
            exclude_doc_id=exclude_doc_id,
            exclude_episode_ids=hop2_exclude,
            min_bm25_score=min_bm25_score,
        )
        return [*hop1, *hop2]

    def retrieve_cumulative_next_hop(
        self,
        prior_episode_ids: Sequence[int],
        prior_attention_weights: Sequence[float],
        *,
        query_terms_seen: set[str],
        dense_query: np.ndarray | None = None,
        keep_prior: int = 3,
        fetch_new: int = 3,
        bm25_weight: float = 0.6,
        min_bm25_score: float = 0.0,
    ) -> list[int]:
        """Inference BS=1 cumulative multi-hop buffer: keep top-3 prior + fetch 3 new (K_ep=6)."""
        ranked_prior = [
            eid
            for eid, _ in sorted(
                zip(prior_episode_ids, prior_attention_weights, strict=True),
                key=lambda pair: pair[1],
                reverse=True,
            )
        ]
        kept = ranked_prior[:keep_prior]
        bridge_terms: list[str] = []
        for eid in kept:
            if eid not in self._records:
                continue
            novel = [
                t
                for t in self._records[eid].term_counts
                if t not in query_terms_seen and t not in _BRIDGE_STOP_TERMS
            ]
            novel.sort(key=self._idf, reverse=True)
            bridge_terms.extend(novel[:2])

        if not bridge_terms:
            return list(kept)

        new_hits = self.retrieve(
            " ".join(bridge_terms),
            dense_query=dense_query,
            top_k=fetch_new,
            bm25_weight=bm25_weight,
            exclude_episode_ids=set(kept),
            min_bm25_score=min_bm25_score,
        )
        query_terms_seen.update(bridge_terms)
        return [*kept, *new_hits]

    def sample_sleep_bridge_pairs(
        self,
        count: int,
        rng: random.Random,
        *,
        extra_excluded_terms: frozenset[str] = frozenset(),
        leakage_filter: ZeroLeakageParaphraseFilter | None = None,
        max_posting_df: int = 64,
    ) -> list[tuple[int, int, str]]:
        """Sample zero-leakage 2-hop episode pairs (e1, e2, bridge_term) for Sleep consolidation.

        Strict scientific purity:
        - Blacklists all 175 node words across the 53 held-out entailment-lab chains so Sleep
          replay can NEVER bridge or synthesize held-out entailment relations.
        - Additionally verifies every paired `(e1.text, e2.text)` against ZeroLeakageParaphraseFilter.
        """
        if count <= 0 or len(self._records) < 2:
            return []

        banned_terms = _BRIDGE_STOP_TERMS | HELD_OUT_CHAIN_NODE_WORDS | extra_excluded_terms
        if leakage_filter is not None:
            lfilter = leakage_filter
        else:
            if self._sleep_lfilter is None:
                self._sleep_lfilter = ZeroLeakageParaphraseFilter()
            lfilter = self._sleep_lfilter

        if (
            not extra_excluded_terms
            and self._sleep_eligible_cache is not None
            and self._sleep_eligible_cache[0] == max_posting_df
        ):
            eligible_terms = self._sleep_eligible_cache[1]
        else:
            eligible_terms = [
                term
                for term, posting in self._postings.items()
                if 2 <= len(posting) <= max_posting_df and term not in banned_terms and len(term) >= 3
            ]
            if not extra_excluded_terms:
                self._sleep_eligible_cache = (max_posting_df, eligible_terms)
        if not eligible_terms:
            return []

        pairs: list[tuple[int, int, str]] = []
        seen_pairs: set[tuple[int, int]] = set()
        max_attempts = max(count * 12, 48)

        for _ in range(max_attempts):
            if len(pairs) >= count:
                break
            bridge = rng.choice(eligible_terms)
            eids = list(self._postings[bridge])
            if len(eids) < 2:
                continue
            e1, e2 = rng.sample(eids, 2)
            pair_key = (min(e1, e2), max(e1, e2))
            if pair_key in seen_pairs:
                continue
            rec1 = self._records[e1]
            rec2 = self._records[e2]
            if rec1.text == rec2.text:
                continue
            # Double-check neither episode mentions any held-out chain entity node.
            if (set(rec1.term_counts.keys()) & HELD_OUT_CHAIN_NODE_WORDS) or (
                set(rec2.term_counts.keys()) & HELD_OUT_CHAIN_NODE_WORDS
            ):
                continue
            if not lfilter.is_safe_document(f"{rec1.text} {rec2.text}"):
                continue
            seen_pairs.add(pair_key)
            pairs.append((e1, e2, bridge))

        return pairs

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "max_episodes": self.max_episodes,
            "key_dim": self.key_dim,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "episodes": [
                {
                    "episode_id": rec.episode_id,
                    "token_ids": list(rec.token_ids),
                    "text": rec.text,
                    "first_read_surprise": rec.first_read_surprise,
                    "doc_id": rec.doc_id,
                    "pinned": rec.pinned,
                }
                for rec in self._records.values()
            ],
        }
        meta_path = out / "episodic_store.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        if self._dense_keys:
            ids = np.asarray(sorted(self._dense_keys.keys()), dtype=np.int64)
            vecs = np.stack([self._dense_keys[int(i)] for i in ids], axis=0)
            np.savez(out / "episodic_keys.npz", ids=ids, keys=vecs)
        return meta_path

    @classmethod
    def load(cls, out_dir: str | Path, *, keys_path: str | Path | None = None) -> TokenIdEpisodicStore:
        out = Path(out_dir)
        meta = json.loads((out / "episodic_store.json").read_text(encoding="utf-8"))
        store = cls(
            max_episodes=int(meta["max_episodes"]),
            key_dim=int(meta["key_dim"]),
            bm25_k1=float(meta["bm25_k1"]),
            bm25_b=float(meta["bm25_b"]),
        )
        id_map: dict[int, int] = {}
        for row in meta["episodes"]:
            new_id = store.add_episode(
                row["text"],
                row["token_ids"],
                surprise=float(row["first_read_surprise"]),
                doc_id=row.get("doc_id"),
                pinned=bool(row.get("pinned", False)),
            )
            id_map[int(row["episode_id"])] = new_id
        eff_keys = Path(keys_path) if keys_path is not None else (out / "episodic_keys.npz")
        if eff_keys.exists():
            npz = np.load(eff_keys)
            for old_id, vec in zip(npz["ids"].tolist(), npz["keys"], strict=True):
                if int(old_id) in id_map:
                    store.set_dense_key(id_map[int(old_id)], vec)
        return store


def _extract_complete_shard_sentences(
    window_tokens: Sequence[int],
    tokenizer: DevelopmentalTokenizer,
) -> list[str]:
    """Decode a raw shard slice into clean document spans with incomplete edge fragments trimmed."""
    eos_id = tokenizer.eos_id
    segments: list[tuple[list[int], bool, bool]] = []
    cur: list[int] = []
    started_at_eos = False
    for tid in window_tokens:
        if int(tid) == eos_id:
            if cur:
                segments.append((cur, started_at_eos, True))
                cur = []
            started_at_eos = True
        else:
            cur.append(int(tid))
    if cur:
        segments.append((cur, started_at_eos, False))

    clean_docs: list[str] = []
    for seg_ids, clean_start, clean_end in segments:
        text = tokenizer.decode(seg_ids, skip_special_tokens=True).strip()
        if not text:
            continue
        sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sents:
            continue
        # Drop the first sentence when the window sliced mid-sentence/mid-word.
        if not clean_start and len(sents) >= 1:
            sents = sents[1:]
        # Drop the last sentence when the window cut off before terminal punctuation / <eos>.
        if not clean_end and sents and sents[-1][-1] not in ".!?":
            sents = sents[:-1]
        if sents:
            clean_docs.append("\n".join(sents))
    return clean_docs


def build_clean_episodic_store(
    texts: Iterable[str],
    tokenizer: DevelopmentalTokenizer,
    *,
    pinned_texts: Iterable[str] = (),
    max_episodes: int = 262_144,
    key_dim: int = 128,
    min_tokens: int = 4,
    max_tokens: int = 24,
    min_content_terms: int = 2,
    stop_when_full: bool = True,
    print_progress: bool = False,
) -> TokenIdEpisodicStore:
    """Build a clean factual episodic store with pinned WPC facts and populated doc_id metadata.

    Pinned texts (e.g., entailment-lab word_prediction_corpus safe facts and forward premises) are
    always retained (`pinned=True`) and assigned high surprise (`5.0`). General corpus sentences
    are restricted to complete `4-24` token sentences (zero mid-word chopping) with at least
    `min_content_terms` non-stopword terms.
    """
    store = TokenIdEpisodicStore(max_episodes=max_episodes, key_dim=key_dim)
    doc_cursor = 0

    pinned_max_tokens = max(max_tokens, 32)
    for text in pinned_texts:
        for sent, tok_ids in segment_text_to_episodes(
            text, tokenizer, min_tokens=min_tokens, max_tokens=pinned_max_tokens
        ):
            store.add_episode(sent, tok_ids, surprise=5.0, doc_id=doc_cursor, pinned=True)
        doc_cursor += 1

    if print_progress:
        print(f"[store] pinned {len(store):,} WPC episodes", flush=True)

    next_log = 50_000
    for text in texts:
        if stop_when_full and len(store) >= max_episodes:
            break
        for sent, tok_ids in segment_text_to_episodes(
            text, tokenizer, min_tokens=min_tokens, max_tokens=max_tokens, split_long_sentences=False
        ):
            if stop_when_full and len(store) >= max_episodes:
                break
            if sent[-1] not in ".!?" or (sent[0].isascii() and sent[0].islower()):
                continue
            terms = extract_index_terms(sent, drop_stopwords=True)
            if len(set(terms)) < min_content_terms:
                continue
            store.add_episode(sent, tok_ids, surprise=1.0, doc_id=doc_cursor, pinned=False)
            if print_progress and len(store) >= next_log:
                print(f"[store] indexed {len(store):,}/{max_episodes:,} episodes", flush=True)
                next_log += 50_000
        doc_cursor += 1

    return store


def main(argv: Sequence[str] | None = None) -> None:
    """CLI to build a clean 256k episodic store from uint16 shards + pinned WPC facts."""
    from dev_slm.data.prepare_corpus import load_entailment_lab_word_corpus_grouped

    parser = argparse.ArgumentParser(description="Build a clean pinned+factual TokenIdEpisodicStore")
    parser.add_argument("--shard-dir", required=True, help="Directory with tokenizer.json and train_*.bin")
    parser.add_argument("--out-dir", required=True, help="Output directory for episodic_store.json")
    parser.add_argument("--max-episodes", type=int, default=262_144)
    parser.add_argument("--key-dim", type=int, default=128)
    parser.add_argument("--max-shard-windows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    shard_dir = Path(args.shard_dir)
    tok = DevelopmentalTokenizer.load(shard_dir / "tokenizer.json")
    safe_docs, held_out_premises = load_entailment_lab_word_corpus_grouped(seed=args.seed)
    pinned = [*safe_docs, *(sent for _, sent in held_out_premises)]

    train_shards = sorted(shard_dir.glob("train_*.bin"))
    curr_manifest_path = shard_dir / "curriculum_manifest.json"
    if not train_shards and curr_manifest_path.exists():
        curr = json.loads(curr_manifest_path.read_text(encoding="utf-8"))
        for stage_sub in (curr.get("stages") or {}).values():
            train_shards.extend(sorted((shard_dir / stage_sub).glob("train_*.bin")))
    if not train_shards:
        raise FileNotFoundError(f"No train_*.bin shards in {shard_dir}")

    def _iter_shard_docs() -> Iterable[str]:
        win_len = 512
        per_shard = max(1, args.max_shard_windows // len(train_shards))
        # Interleave round-robin across all train shards so stopping at max_episodes stays balanced.
        shard_iters: list[tuple[np.memmap, list[int]]] = []
        for sp in train_shards:
            mm = np.memmap(sp, dtype=np.uint16, mode="r")
            n_win = len(mm) // win_len
            if n_win <= 0:
                continue
            stride = max(1, n_win // per_shard)
            shard_iters.append((mm, list(range(0, n_win, stride))[:per_shard]))

        emitted = 0
        max_rounds = max((len(idxs) for _, idxs in shard_iters), default=0)
        for r_idx in range(max_rounds):
            for mm, idxs in shard_iters:
                if r_idx >= len(idxs):
                    continue
                if emitted >= args.max_shard_windows:
                    return
                w_idx = idxs[r_idx]
                toks = mm[w_idx * win_len : (w_idx + 1) * win_len].tolist()
                yield from _extract_complete_shard_sentences(toks, tok)
                emitted += 1

    store = build_clean_episodic_store(
        _iter_shard_docs(),
        tok,
        pinned_texts=pinned,
        max_episodes=args.max_episodes,
        key_dim=args.key_dim,
        stop_when_full=True,
        print_progress=True,
    )
    meta_path = store.save(args.out_dir)
    print(f"Saved clean episodic store ({len(store):,} episodes) to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
