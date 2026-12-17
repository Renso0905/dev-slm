"""Query-local graph retrieval and joint reading of related, unchanged source episodes."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import torch

from dev_slm.memory.batcher import EpisodicMemoryBatch, pack_chunk_episodes
from dev_slm.memory.store import TokenIdEpisodicStore, extract_index_terms


class AssociationGraph:
    """M4. A bounded walk on the frozen store's BM25 postings. No generated facts.

    Each term gets a small neighborhood of salient observations. First-read
    surprise is a bounded prior, never an exclusion filter on the store.
    """

    def __init__(self, store: TokenIdEpisodicStore):
        self.store = store
        store._ensure_sparse_index()
        self.index = store._bm25_csr_t
        self.salience = np.array(
            [min(5.0, max(1.0, store.get(e).first_read_surprise)) for e in store._row_to_eid], dtype=np.float32
        )
        # Cache only postings, never queries, predictions or model activations.
        self.neighbors = lru_cache(maxsize=4096)(self._neighbors)

    def _neighbors(self, term: str) -> tuple[tuple[int, float], ...]:
        col = self.store._term_to_col.get(term)
        if col is None or self.index is None:
            return ()
        left, right = self.index.indptr[col : col + 2]
        rows = self.index.indices[left:right]
        weights = self.index.data[left:right] * self.salience[rows]
        order = np.lexsort((rows, -weights))[:12]
        if not len(order):
            return ()
        # Suppress weak, incidental mentions when a strong observation exists.
        minimum = 0.4 * weights[order[0]]
        return tuple((self.store._row_to_eid[rows[i]], float(weights[i])) for i in order if weights[i] >= minimum)

    def retrieve(self, query: str, dense: np.ndarray | None, *, budget: int, limit: int = 8) -> list[int]:
        if self.store._dirty_sparse or self.store._bm25_csr_t is not self.index:
            raise RuntimeError("Rebuild the association graph after editing the frozen store")
        freq = Counter(extract_index_terms(query))
        anchors = {t: min(3, n) * self.store._idf(t) for t, n in freq.items() if t in self.store._term_to_col}
        if not anchors or budget <= 0 or limit <= 0:
            return []
        terms = sorted(anchors, key=lambda t: (-anchors[t], t))[:8]
        seed = {t: anchors[t] / sum(anchors[s] for s in terms) for t in terms}
        frontier = seed
        scores = Counter()
        direct = set()
        # Three alternating term -> observation -> term steps with restart.
        for depth in range(3):
            mass = Counter()
            for t, p in frontier.items():
                neighbors = self.neighbors(t)
                total = sum(w for _, w in neighbors)
                for eid, w in neighbors:
                    mass[eid] += p * w / total
            if not depth:
                direct = set(mass)
            scores.update(mass)
            if depth == 2:
                break
            outgoing = defaultdict(float)
            for eid, p in mass.most_common(12):
                rec = self.store.get(eid)
                # Rare terms make better bridges. Don't diffuse via high-degree hubs.
                candidates = [t for t in rec.term_counts if t not in anchors and len(self.neighbors(t)) in range(2, 9)]
                if not candidates:
                    continue
                total = sum(self.store._idf(t) for t in candidates)
                for t in candidates:
                    outgoing[t] += p * self.store._idf(t) / total
            if not outgoing:
                break
            best = sorted(outgoing, key=lambda t: (-outgoing[t], t))[:8]
            norm = sum(outgoing[t] for t in best)
            frontier = {t: 0.25 * p for t, p in seed.items()}
            frontier.update({t: 0.75 * outgoing[t] / norm for t in best})

        def rank(eid):
            key = self.store._dense_keys.get(eid)
            cosine = float(dense @ key) if dense is not None and key is not None else 0.0
            return (-scores[eid] * (1 + 0.3 * cosine), eid)

        # Always preserve a query anchor. Never partially include a source.
        ranked = sorted(scores, key=rank)
        first = next((e for e in ranked if e in direct and len(self.store.get(e).token_ids) <= budget), None)
        if first is None:
            return []
        selected = []
        for eid in [first] + [e for e in ranked if e != first]:
            n = len(self.store.get(eid).token_ids)
            if n <= budget and scores[eid] >= 0.03 * scores[first]:
                selected.append(eid)
                budget -= n
                if len(selected) == limit:
                    break
        return selected


def evidence_groups(
    store: TokenIdEpisodicStore, ids: Sequence[int], query: str, *, budget: int, max_group_tokens: int = 32
) -> list[list[int]]:
    """M5. Bind shared terms within the same bidirectional Prelude receptive field.

    Keep distinct groups for disconnected observations. Link by rare shared
    terms, never by answer options, relation-specific rules or inferred edges.
    """
    anchors = set(extract_index_terms(query))
    pending = []
    for eid in dict.fromkeys(ids):
        size = len(store.get(eid).token_ids)
        if size > budget:
            break
        pending.append(eid)
        budget -= size

    # A repeated predicate ("x meets y", "a meets b") is not evidence of
    # shared participants. Use only boundary content terms as bridge candidates.
    def endpoints(eid):
        terms = store.get(eid).terms
        return {terms[0], terms[-1]} - anchors if terms else set()

    links = {e: endpoints(e) for e in pending}
    counts = Counter(t for terms in links.values() for t in terms)
    groups = []
    while pending:
        root = pending.pop(0)
        group = [root]
        remaining = max_group_tokens - len(store.get(root).token_ids)
        while pending and remaining > 0:

            def strength(eid, tail=group[-1]):
                common = links[tail] & links[eid]
                return max((store._idf(t) for t in common if counts[t] <= 3), default=0.0)

            choices = [e for e in pending if len(store.get(e).token_ids) <= remaining and strength(e) > 0]
            if not choices:
                break
            nxt = max(choices, key=strength)
            pending.remove(nxt)
            group.append(nxt)
            remaining -= len(store.get(nxt).token_ids)
        groups.append(group)
    return groups


def pack_bound_evidence(
    store: TokenIdEpisodicStore, groups: Sequence[Sequence[int]], *, chunk_size: int, k_mem: int, pad_id: int
) -> EpisodicMemoryBatch | None:
    """Ephemeral windows share Prelude states and a live key. Never edit source records."""
    windows = TokenIdEpisodicStore(max_episodes=max(1, len(groups)), key_dim=store.key_dim)
    ids = []
    for group in groups:
        tokens = tuple(token for eid in group for token in store.get(eid).token_ids)
        ids.append(windows.add_episode(" ".join(store.get(e).text for e in group), tokens))
    batch = pack_chunk_episodes(windows, [[ids]], chunk_size=chunk_size, k_mem=k_mem, pad_id=pad_id)
    if batch is not None:
        # A temporary window may contain several records. Undo the concatenation for copying.
        origins = [(0, eid, i, 0) for group in groups for eid in group for i in range(len(store.get(eid).token_ids))]
        visible = torch.tensor(origins[:k_mem], dtype=torch.long)
        batch.origins[0, 0, :len(visible)] = visible
    return batch
