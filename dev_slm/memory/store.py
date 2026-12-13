"""Deduplicated novelty+IDF Token-ID Episodic Store with Hybrid BM25+Symbol and Dense Retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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

    def _evict_lowest(self) -> None:
        if not self._records:
            return
        victim_id = min(self._records, key=lambda eid: self._retention_score(self._records[eid]))
        rec = self._records.pop(victim_id)
        self._token_to_id.pop(rec.token_ids, None)
        self._dense_keys.pop(victim_id, None)
        self._total_term_len -= len(rec.terms)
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
        for term in term_counts:
            self._postings.setdefault(term, set()).add(eid)
        if dense_key is not None:
            self.set_dense_key(eid, dense_key)
        return eid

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
