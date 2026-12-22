"""Bounded neural reranking with lexical coverage and a training-only continuation mixture."""

import math
from dataclasses import dataclass

import torch

from dev_slm_liquid.v7.search import pack
from dev_slm_liquid.v71.model import Search as BaseSearch


@dataclass
class Pool:
    scores: torch.Tensor
    tokens: tuple
    links: tuple
    origins: tuple

    def likelihood(self, targets, vocab):
        # Bag-of-tokens predictive distribution. No relevance labels or supporting IDs.
        # Fixed background keeps the estimate finite for absent tokens.
        y = targets[targets != -100]
        if not len(y):
            return self.scores.sum() * 0
        hits = torch.stack([(y[:, None] == row).float().mean(-1) for row in self.tokens], -1)
        # Reward an observed bridge as well as a literal continuation. A pure
        # unigram mixture would train against the first page of a two-hop read.
        if self.links:
            hits = torch.stack(
                [
                    0.5 * (hits[:, i] + hits[:, list(neighbors)].mean(-1)) if neighbors else hits[:, i]
                    for i, neighbors in enumerate(self.links)
                ],
                -1,
            )
        mass = (hits * self.scores.float().softmax(0)).sum(-1)
        return -(0.95 * mass + 0.05 / vocab).log().mean()


class Search(BaseSearch):
    def __init__(self, model, catalog, prefix):
        super().__init__(model, catalog.book, prefix)
        self.catalog = catalog
        self.pools = []
        self.bridge = ()
        self.round = 0

    def coverage(self, i):
        ids = self.index.counts[i]
        n = len(self.book.pages)

        def overlap(terms):
            return sum(math.log((n + 1) / (self.index.df[t] + 0.5)) for t in set(terms) if t in ids and t >= 16)

        return overlap(self.terms) + 2 * overlap(self.bridge)

    def read(self, model, q, options, fetch):
        book = self.book
        if self.query is None or not options.fixed_query:
            self.query = q
        terms = self.terms + self.extra
        found = ()
        if fetch and self.calls < 4:
            self.calls += 1
            found = self.index.fetch(terms, model.dq(self.query))
            self.candidates = tuple(dict.fromkeys(found + self.packed))
            missing = [i for i in self.candidates if i not in self.pooled]
            if missing:
                live = model.pages([book.pages[i] for i in missing], q.device)
                for dst, values in zip((self.rows, self.states, self.pooled), live, strict=True):
                    dst.update(zip(missing, values, strict=True))
        candidates = self.candidates
        _, scores = model.select(book, candidates, q, self.pooled, options)
        raw = torch.stack([scores[i] for i in candidates])
        valid = [i for i in candidates if len(book.pages[i].ids) <= options.budget]
        if valid and options.evidence and model.training and torch.is_grad_enabled() and options.retrieval_grad:
            from .direction import intent

            facts = {i: self.catalog.facts[i] for i in valid if i in self.catalog.facts}
            direction = intent(self.catalog, options, list(facts.values()))[2]
            links = ()
            if direction != "off":
                endpoints = {
                    i: (f.subject, f.obj) if direction == "forward" else (f.obj, f.subject) for i, f in facts.items()
                }
                links = tuple(
                    tuple(
                        k
                        for k, j in enumerate(valid)
                        if i != j and i in endpoints and j in endpoints and endpoints[i][1] == endpoints[j][0]
                    )
                    for i in valid
                )
            self.pools.append(
                Pool(
                    torch.stack([scores[i] for i in valid]),
                    tuple(self.rows[i] for i in valid),
                    links,
                    tuple(book.pages[i].uid for i in valid),
                )
            )
        priority = raw.detach().clone()
        if options.lexical:
            boost = raw.new_tensor([self.coverage(i) for i in candidates])
            priority += 4 * boost
            # Reserve the best literal match even when all learned scores are uninformative.
            if valid:
                best = min(valid, key=lambda i: (-self.coverage(i), book.pages[i].uid))
                if self.coverage(best) > 0:
                    priority[candidates.index(best)] = priority.max() + 2
        selected = pack(book, candidates, priority, options.budget)
        explore = None
        if model.training and options.explore:
            tail = [i for i in valid if i not in selected]
            if tail:
                explore = tail[(options.cursor + self.round) % len(tail)]
                priority[candidates.index(explore)] = priority.max() + 1
                selected = pack(book, candidates, priority, options.budget)
        self.round += 1
        self.packed = selected

        def names(indices):
            return tuple(book.pages[i].uid for i in indices)

        trace = dict(
            terms=terms,
            fetched=names(found),
            candidates=names(candidates),
            packed=names(selected),
            retained=names(selected),
            scores=raw.detach().cpu(),
            priority=priority.cpu(),
            exploration=book.pages[explore].uid if explore in selected else None,
            query=model.dq(self.query).detach().float().cpu(),
            edition=book.scope.edition if book.scope else None,
        )
        return selected, scores, trace

    def expand(self, model, q, ev, ids, bridge):
        self.bridge = bridge
        super().expand(model, q, ev, ids, bridge)
