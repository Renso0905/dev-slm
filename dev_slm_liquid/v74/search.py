"""Bounded neural reranking with lexical coverage and a training-only continuation mixture."""

import math

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v7.search import pack
from dev_slm_liquid.v71.model import Search as BaseSearch
from dev_slm_liquid.v73.search import Pool as BasePool


class Pool(BasePool):
    def likelihood(self, targets, vocab):
        # A bridge and its endpoint should not compete for credit for the
        # same observed continuation. Contrast each with nonmatching rows.
        y = targets[targets != -100]
        scores = self.scores.float()
        if not len(y):
            return scores.sum() * 0
        direct = torch.stack([(y[:, None] == row).any(-1) for row in self.tokens], 1)
        hit = direct
        if self.links:
            hit = torch.stack([direct[:, [i, *neighbors]].any(-1) for i, neighbors in enumerate(self.links)], 1)
        negative = scores.expand_as(hit).masked_fill(hit, -1e4)
        other = torch.logsumexp(negative, 1, keepdim=True)
        loss = F.softplus(other - scores) * hit
        return (loss.sum(-1) / hit.sum(-1).clamp_min(1)).mean()


class Search(BaseSearch):
    def __init__(self, model, catalog, prefix):
        super().__init__(model, catalog.book, prefix)
        self.catalog = catalog
        self.pools = []
        self.bridge = ()
        self.round = 0
        self.admitted = {}

    def with_endpoint(self, chosen, path, options):
        """Re-use a previously admitted endpoint within the same hard budget."""
        if not path.support().sufficient or path.selected.index in chosen:
            return chosen
        final = path.selected.index
        if final not in self.admitted:
            raise RuntimeError("Endpoint was never admitted")
        rows = [final]
        left = options.budget - len(self.book.pages[final].ids)
        for i in chosen:
            n = len(self.book.pages[i].ids)
            if n <= left and len(rows) < 8:
                rows.append(i)
                left -= n
        return tuple(rows)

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
        if options.late_interaction:
            # Query-conditioned soft token matching even for rejected candidates.
            # Shared projections give token-level similarity a usable geometry
            # before fitting. Context steers it without any literal-match test.
            words = model.rk(unit(model.tokens(q.new_tensor(terms, dtype=torch.long)))).float()
            probe = F.normalize(words + 0.5 * model.rq(q).float(), dim=-1)
            for i in candidates:
                keys = model.rk(unit(model.tokens(self.rows[i])) + 0.5 * unit(self.states[i])).float()
                sim = probe @ F.normalize(keys, dim=-1).T
                scores[i] = scores[i] + 12 * (sim * (10 * sim).softmax(-1)).sum(-1).mean()
        raw = torch.stack([scores[i] for i in candidates])
        valid = [i for i in candidates if len(book.pages[i].ids) <= options.budget]
        if valid and options.evidence and model.training and torch.is_grad_enabled() and options.retrieval_grad:
            from .path import intent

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
            priority += 4 * options.coverage_scale * boost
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
        self.admitted.update((i, scores[i]) for i in selected)

        def names(indices):
            return tuple(book.pages[i].uid for i in indices)

        trace = dict(
            terms=terms,
            fetched=names(found),
            candidates=names(candidates),
            packed=names(selected),
            retained=names(selected),
            learned=options.late_interaction,
            coverage_scale=options.coverage_scale if options.lexical else 0.0,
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
