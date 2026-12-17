"""M6: bounded, same-checkpoint exploration of the frozen episode graph."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from dev_slm.eval.torch_backend import TorchSlmEvalBackend
from dev_slm.memory import extract_index_terms


def margin(scores):
    if len(scores) < 2:
        return float("inf")
    first, second = sorted(scores, reverse=True)[:2]
    return first - second


class RecursiveReader(TorchSlmEvalBackend):
    """A child ranks possible search terms. Only source observations enter the final read.

    The call budget includes the initial prediction and a reserved verification
    pass. No generated statement is added to either memory store.
    """

    def __init__(self, *args, max_calls=4, confidence_gap=2.0, **kwargs):
        if (
            not isinstance(max_calls, int)
            or not 1 <= max_calls <= 6
            or not np.isfinite(confidence_gap)
            or confidence_gap < 0
        ):
            raise ValueError("Use 1..6 calls and a nonnegative confidence gap")
        super().__init__(*args, associative_retrieval=True, bind_evidence=True, **kwargs)
        self.max_calls = max_calls
        self.confidence_gap = confidence_gap
        self.trace = []
        self._selection = None

    @contextmanager
    def _using(self, query, ids):
        previous = self._selection
        self._selection = (query, ids)
        try:
            yield
        finally:
            self._selection = previous

    def _encode_prompt_episodic_memory(self, prompt_ids, prompt_text=None):
        if self._selection is not None:
            return self._encode_selected(prompt_ids, *self._selection)
        return super()._encode_prompt_episodic_memory(prompt_ids, prompt_text)

    def _snapshot(self):
        return (self.last_query_text, self.last_retrieved_episodes, self.last_evidence_groups,
                self.last_loops_run, self.copy_trace)

    def _restore(self, snapshot):
        (self.last_query_text, self.last_retrieved_episodes, self.last_evidence_groups,
         self.last_loops_run, self.copy_trace) = snapshot

    def _sources(self):
        return [int(e["id"]) for e in self.last_retrieved_episodes]

    def _search(self, query, focus, ids, seen, remaining):
        """Recursively follow novel terms, always keeping the root and its supporting source."""
        if not remaining or not ids or self._association is None:
            return ids
        store = self.episodic_store
        candidates = {}
        for eid in ids:
            words = store.get(eid).terms
            for t in words[:1] + words[-1:]:
                if t not in seen and any(i not in ids for i, _ in self._association.neighbors(t)):
                    candidates.setdefault(t, eid)
        if not candidates:
            return ids
        terms = sorted(candidates, key=lambda t: (-store._idf(t), t))[:6]
        # A short, choice-free child task. Never read demonstration or array tokens here.
        with self._using(query, ids):
            scores = super().score_continuations(f"Topic: {focus}\nRelated:", [f" {t}\n" for t in terms])
        term = terms[int(np.argmax(scores))]
        pivot = candidates[term]
        dense = self._compute_dense_query(self.tokenizer.encode(term))
        hits = self._association.retrieve(term, dense, budget=self.mem_k_tokens)
        novel = [e for e in hits if e not in ids]
        selected = []
        left = self.mem_k_tokens
        # Keep the root, the pivot's path and room for new observations.
        support = next((g for g in self.last_evidence_groups if pivot in g), [pivot])
        for eid in dict.fromkeys([ids[0], *support, *novel[:2], *ids]):
            n = len(store.get(eid).token_ids)
            if n <= left and len(selected) < 8:
                selected.append(eid)
                left -= n
        self.trace.append(dict(action="bridge", term=term, support=pivot, ids=selected))
        if not set(selected).difference(ids):
            return ids
        return self._search(query, term, selected, seen | {term}, remaining - 1)

    def _explore(self, reserved):
        query = self.last_query_text
        initial = self._sources()
        snapshot = self._snapshot()
        try:
            ids = self._search(
                query,
                query,
                initial,
                set(extract_index_terms(query)),
                max(0, self.max_calls - len(self.trace) - reserved),
            )
        finally:
            self._restore(snapshot)
        return ids if set(ids) != set(initial) else []

    @torch.no_grad()
    def score_continuations(self, prompt, continuations):
        self.trace = []
        if not continuations:
            return []
        direct = super().score_continuations(prompt, continuations)
        self.trace.append(
            dict(
                action="direct",
                ids=self._sources(),
                prediction=int(np.argmax(direct)),
                gap=margin(direct) if len(direct) > 1 else None,
            )
        )
        if margin(direct) >= self.confidence_gap:
            return direct
        ids = self._explore(reserved=1)
        if not ids:
            return direct
        snapshot = self._snapshot()
        with self._using(self.last_query_text, ids):
            checked = super().score_continuations(prompt, continuations)
        # Keep a complete set of raw chain-rule scores from one shared prefill.
        agree = int(np.argmax(checked)) == int(np.argmax(direct))
        accept = agree or margin(checked) > margin(direct)
        self.trace.append(dict(action="verify", ids=ids, agree=agree, accepted=accept, gap=margin(checked)))
        if not accept:
            self._restore(snapshot)
            return direct
        return checked

    @torch.no_grad()
    def generate(self, prompt, **kwargs):
        self.trace = []
        draft = super().generate(prompt, **kwargs)
        self.trace.append(dict(action="draft", ids=self._sources()))
        ids = self._explore(reserved=2)
        if not ids:
            return draft
        snapshot = self._snapshot()
        with self._using(self.last_query_text, ids):
            revision = super().generate(prompt, **kwargs)
            self.trace.append(dict(action="revision", ids=ids))
            if revision and revision != draft:
                scores = super().score_continuations(prompt, [f" {s}\n" for s in (draft, revision)])
                accept = scores[1] > scores[0]
                self.trace.append(dict(action="verify", accepted=accept, ids=ids))
                if accept:
                    return revision
        self._restore(snapshot)
        return draft
