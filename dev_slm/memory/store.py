"""Deduplicated novelty+IDF Token-ID Episodic Store with Hybrid BM25+Symbol and Dense Retrieval."""

from __future__ import annotations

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

from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.tokenizer.pretokenizer import PROTECTED_RELATIONAL_SYMBOLS

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# Keep protected relational symbols, hyphenated compounds (double-u, pull-out), and alpha words intact.
_INDEX_TERM_RE = re.compile(
    r"("
    + "|".join(re.escape(s) for s in PROTECTED_RELATIONAL_SYMBOLS)
    + r"|[A-Za-z]+(?:-[A-Za-z]+)+|[A-Za-z]+)"
)
_SYMBOL_SET: frozenset[str] = frozenset(PROTECTED_RELATIONAL_SYMBOLS)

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
# Relation verbs excluded when selecting novel hop bridge entities in multi-hop expansion.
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
    }
)


def extract_index_terms(text: str, *, drop_stopwords: bool = True) -> tuple[str, ...]:
    """Extract normalized whole words, hyphenated compounds, and all 10 relational symbols."""
    terms: list[str] = []
    for raw in _INDEX_TERM_RE.findall(text):
        if raw in _SYMBOL_SET:
            terms.append(raw)
        else:
            low = raw.lower()
            if drop_stopwords and low in _STOPWORDS and len(low) > 1:
                continue
            terms.append(low)
    return tuple(terms)


def segment_text_to_episodes(
    text: str,
    tokenizer: DevelopmentalTokenizer,
    *,
    min_tokens: int = 4,
    max_tokens: int = 24,
) -> list[tuple[str, tuple[int, ...]]]:
    """Split text at natural sentence/clause boundaries into 4-24 token atomic episodes."""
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
        else:
            # Slice long sentences into non-overlapping clause-sized chunks (<= max_tokens).
            for start in range(0, len(ids), max_tokens):
                chunk = ids[start : start + max_tokens]
                if len(chunk) >= min_tokens:
                    episodes.append((tokenizer.decode(chunk), tuple(chunk)))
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


class TokenIdEpisodicStore:
    """Deduplicated novelty+IDF Token-ID store with hybrid BM25+Symbol and dense lookup."""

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
        self._total_term_len = 0
        self._next_id = 0
        self._rng = random.Random(42)
        self._dirty_sparse = True
        self._term_to_col: dict[str, int] = {}
        self._row_to_eid: list[int] = []
        self._bm25_csr_t: sparse.csc_matrix | None = None
        self._eid_top_bridge: dict[int, tuple[str, ...]] = {}

    def __len__(self) -> int:
        return len(self._records)

    def get(self, episode_id: int) -> EpisodeRecord:
        return self._records[episode_id]

    def all_episode_ids(self) -> list[int]:
        return list(self._records.keys())

    def _idf(self, term: str) -> float:
        n_docs = len(self._records)
        df = len(self._postings.get(term, ()))
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0) if n_docs > 0 else 0.0

    def _retention_score(self, rec: EpisodeRecord) -> float:
        if not rec.terms:
            return rec.first_read_surprise
        mean_idf = sum(self._idf(t) for t in rec.term_counts) / float(len(rec.term_counts))
        return rec.first_read_surprise * max(0.1, mean_idf)

    def _evict_lowest(self, sample_k: int = 64) -> None:
        if not self._records:
            return
        if len(self._records) <= sample_k:
            candidates = list(self._records.keys())
        else:
            candidates = self._rng.sample(list(self._records.keys()), sample_k)
        victim_id = min(candidates, key=lambda eid: self._retention_score(self._records[eid]))
        rec = self._records.pop(victim_id)
        self._token_to_id.pop(rec.token_ids, None)
        self._dense_keys.pop(victim_id, None)
        self._total_term_len -= len(rec.terms)
        self._dirty_sparse = True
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
    ) -> int:
        """Insert episode with canonical token-ID deduplication & novelty+IDF eviction."""
        tok_tuple = tuple(int(t) for t in token_ids)
        existing_id = self._token_to_id.get(tok_tuple)
        if existing_id is not None:
            # Deduplicated replay: retain max first-read surprise and optionally refresh key.
            rec = self._records[existing_id]
            if surprise > rec.first_read_surprise:
                rec.first_read_surprise = surprise
            if dense_key is not None:
                self.set_dense_key(existing_id, dense_key)
            return existing_id

        if len(self._records) >= self.max_episodes:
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
        )
        self._records[eid] = rec
        self._token_to_id[tok_tuple] = eid
        self._total_term_len += len(terms)
        self._dirty_sparse = True
        for term in term_counts:
            self._postings.setdefault(term, set()).add(eid)
        if dense_key is not None:
            self.set_dense_key(eid, dense_key)
        return eid

    def _ensure_sparse_index(self) -> None:
        """Build cached scipy.sparse BM25 matrix [V_terms, N_episodes] and bridge-term cache once."""
        if not self._dirty_sparse and self._bm25_csr_t is not None:
            return
        self._row_to_eid = list(self._records.keys())
        self._term_to_col = {term: col for col, term in enumerate(self._postings.keys())}
        n_docs = len(self._row_to_eid)
        n_terms = len(self._term_to_col)
        if n_docs == 0 or n_terms == 0:
            self._bm25_csr_t = sparse.csc_matrix((0, 0), dtype=np.float32)
            self._eid_top_bridge = {}
            self._dirty_sparse = False
            return

        avgdl = max(1.0, self._total_term_len / float(n_docs))
        idfs = {term: self._idf(term) for term in self._term_to_col}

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

        # Shape [V_terms, N_docs] in CSR so Q[B, V_terms] @ M[V_terms, N_docs] returns sparse [B, N_docs].
        self._bm25_csr_t = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_terms, n_docs),
        )
        self._eid_top_bridge = bridge_map
        self._dirty_sparse = False

    def retrieve_batch(
        self,
        query_texts: Sequence[str],
        *,
        top_k: int = 4,
    ) -> list[list[int]]:
        """Vectorized C-level scipy.sparse BM25 retrieval for hundreds of queries in milliseconds."""
        if not query_texts or not self._records or top_k <= 0:
            return [[] for _ in query_texts]
        self._ensure_sparse_index()
        assert self._bm25_csr_t is not None
        if self._bm25_csr_t.shape[0] == 0 or self._bm25_csr_t.shape[1] == 0:
            return [[] for _ in query_texts]

        q_rows: list[int] = []
        q_cols: list[int] = []
        for q_idx, text in enumerate(query_texts):
            if not text:
                continue
            for term in set(extract_index_terms(text, drop_stopwords=True)):
                col = self._term_to_col.get(term)
                if col is not None:
                    q_rows.append(q_idx)
                    q_cols.append(col)

        if not q_rows:
            return [[] for _ in query_texts]

        q_mat = sparse.csr_matrix(
            (
                np.ones(len(q_rows), dtype=np.float32),
                (np.asarray(q_rows, dtype=np.int32), np.asarray(q_cols, dtype=np.int32)),
            ),
            shape=(len(query_texts), self._bm25_csr_t.shape[0]),
        )
        scores_csr = (q_mat @ self._bm25_csr_t).tocsr()

        indptr = scores_csr.indptr
        indices = scores_csr.indices
        data = scores_csr.data
        row_to_eid = self._row_to_eid

        results: list[list[int]] = []
        for q_idx in range(len(query_texts)):
            s, e = indptr[q_idx], indptr[q_idx + 1]
            if s == e:
                results.append([])
                continue
            row_idx = indices[s:e]
            row_val = data[s:e]
            if len(row_val) <= top_k:
                order = np.argsort(-row_val)
                top_cols = row_idx[order]
            else:
                part = np.argpartition(-row_val, top_k - 1)[:top_k]
                order = part[np.argsort(-row_val[part])]
                top_cols = row_idx[order]
            results.append([row_to_eid[int(c)] for c in top_cols])
        return results

    def retrieve_two_hop_batch(
        self,
        query_texts: Sequence[str],
        *,
        hop1_k: int = 4,
        hop2_k: int = 4,
    ) -> list[list[int]]:
        """Batch 2-hop sparse BM25 retrieval: hop1 + precomputed IDF bridge terms -> hop2."""
        hop1_lists = self.retrieve_batch(query_texts, top_k=hop1_k)
        if hop2_k <= 0 or not self._records:
            return hop1_lists

        hop2_queries: list[str] = []
        for q_text, h1 in zip(query_texts, hop1_lists, strict=True):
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

        hop2_lists = self.retrieve_batch(hop2_queries, top_k=hop2_k + hop1_k)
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
    ) -> int:
        """Segment and index a corpus of texts into the deduplicated store."""
        added = 0
        for doc_idx, text in enumerate(texts):
            for sent, tok_ids in segment_text_to_episodes(
                text, tokenizer, min_tokens=min_tokens, max_tokens=max_tokens
            ):
                before = len(self._records)
                self.add_episode(sent, tok_ids, surprise=base_surprise, doc_id=doc_idx)
                if len(self._records) > before:
                    added += 1
        return added

    def set_dense_key(self, episode_id: int, key: np.ndarray) -> None:
        vec = np.asarray(key, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.key_dim:
            raise ValueError(f"Expected dense key dim {self.key_dim}, got {vec.shape[0]}")
        norm = float(np.linalg.norm(vec))
        self._dense_keys[episode_id] = (vec / max(norm, 1e-8)).astype(np.float16)

    def retrieve(
        self,
        query_text: str,
        *,
        dense_query: np.ndarray | None = None,
        top_k: int = 4,
        bm25_weight: float = 0.7,
        exclude_doc_id: int | None = None,
        exclude_episode_ids: frozenset[int] | set[int] = frozenset(),
    ) -> list[int]:
        """Hybrid BM25+Symbol and dense cosine retrieval returning up to top_k episode IDs."""
        if not self._records or top_k <= 0:
            return []

        q_terms = extract_index_terms(query_text, drop_stopwords=True)
        avgdl = max(1.0, self._total_term_len / float(len(self._records)))

        bm25_scores: dict[int, float] = {}
        for term in set(q_terms):
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self._idf(term)
            for eid in posting:
                if eid in exclude_episode_ids:
                    continue
                rec = self._records[eid]
                if exclude_doc_id is not None and rec.doc_id == exclude_doc_id:
                    continue
                tf = rec.term_counts[term]
                dl = max(1, len(rec.terms))
                denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / avgdl))
                bm25_scores[eid] = bm25_scores.get(eid, 0.0) + idf * (tf * (self.bm25_k1 + 1.0) / denom)

        candidates: set[int] = set(bm25_scores.keys())
        dense_scores: dict[int, float] = {}
        if dense_query is not None and self._dense_keys:
            q_vec = np.asarray(dense_query, dtype=np.float32).reshape(-1)
            q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
            # Score BM25 candidates plus a bounded dense scan if BM25 returned few hits.
            scan_ids = list(candidates) if len(candidates) >= top_k * 4 else list(self._dense_keys.keys())
            for eid in scan_ids:
                if eid in exclude_episode_ids or eid not in self._dense_keys:
                    continue
                rec = self._records[eid]
                if exclude_doc_id is not None and rec.doc_id == exclude_doc_id:
                    continue
                dense_scores[eid] = float(np.dot(q_vec, self._dense_keys[eid].astype(np.float32)))
                candidates.add(eid)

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
    ) -> list[int]:
        """Pre-fetch up to hop1_k + hop2_k (<= 8) episodes: 1-hop hits + 2-hop IDF bridge hits."""
        hop1 = self.retrieve(
            query_text,
            dense_query=dense_query,
            top_k=hop1_k,
            bm25_weight=bm25_weight,
            exclude_doc_id=exclude_doc_id,
            exclude_episode_ids=exclude_episode_ids,
        )
        if not hop1 or hop2_k <= 0:
            return hop1

        # Extract highest-IDF novel bridge terms from top-2 1-hop episodes.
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

        new_hits = self.retrieve(
            " ".join(bridge_terms),
            dense_query=dense_query,
            top_k=fetch_new,
            bm25_weight=bm25_weight,
            exclude_episode_ids=set(kept),
        )
        query_terms_seen.update(bridge_terms)
        return [*kept, *new_hits]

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
    def load(cls, out_dir: str | Path) -> TokenIdEpisodicStore:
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
            )
            id_map[int(row["episode_id"])] = new_id
        keys_path = out / "episodic_keys.npz"
        if keys_path.exists():
            npz = np.load(keys_path)
            for old_id, vec in zip(npz["ids"].tolist(), npz["keys"], strict=True):
                if int(old_id) in id_map:
                    store.set_dense_key(id_map[int(old_id)], vec)
        return store
