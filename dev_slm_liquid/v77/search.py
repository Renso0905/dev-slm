"""Bounded neural reranking with lexical coverage and a training-only continuation mixture."""

import math

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v7.search import pack
from dev_slm_liquid.v71.model import Search as BaseSearch
from dev_slm_liquid.v73.search import Pool as BasePool
from dev_slm_liquid.v76.path import intent


def continuations(catalog, valid, options, rows):
    """Route observed continuation credit through compatible, fetched edges only.

    Each row holds the legal final spans it can reach. No target enters retrieval.
    Unknown syntax and ambiguous endpoints provide no auxiliary supervision.
    """
    facts = {i: catalog.facts[i] for i in valid if i in catalog.facts}
    start, suffix, mode = intent(catalog, options, list(facts.values()))
    empty = tuple(row[:0] for row in rows)
    if not start or not suffix or mode == "off" or not options.traversal:
        return empty
    if not catalog.unique(start, suffix, mode, options):
        return empty
    frontier = {(start, suffix): set()}
    done = {}
    for depth in range(options.rounds):
        reverse = (options.directions[depth] if depth < len(options.directions) else mode) == "reverse"
        later = {}
        for (node, rest), history in frontier.items():
            for j, i in enumerate(valid):
                f = facts.get(i)
                if not f or (f.subject, f.predicate) in catalog.unsettled:
                    continue
                src, end = (f.obj, f.subject) if reverse else (f.subject, f.obj)
                if node != src or rest[: len(f.predicate)] != f.predicate:
                    continue
                tail = rest[len(f.predicate) :]
                if tail:
                    later.setdefault((end, tail), set()).update(history | {j})
                else:
                    a, b = f.slices[0 if reverse else 2]
                    span = catalog.book.pages[i].ids[a:b]
                    done.setdefault(span, set()).update(history | {j})
        frontier = later
        if not frontier:
            break
    if len(done) != 1:
        return empty
    ((span, participants),) = done.items()
    return tuple(row.new_tensor(span) if j in participants else row[:0] for j, row in enumerate(rows))


class Pool(BasePool):
    def likelihood(self, targets, vocab):
        scores = self.scores.float()
        y = targets[targets != -100]
        if not len(y):
            return scores.sum() * 0
        # Require the whole observed endpoint at the cut. A common token alone
        # or its presence later in the text must never induce a positive.
        hit = torch.stack(
            [
                (y[: len(row)] == row).all() if 0 < len(row) <= len(y) else y.new_zeros((), dtype=torch.bool)
                for row in self.tokens
            ]
        )[None]
        negative = scores.expand_as(hit).masked_fill(hit, -1e4)
        other = torch.logsumexp(negative, 1, keepdim=True)
        loss = F.softplus(other - scores) * hit
        return (loss.sum(-1) / hit.sum(-1).clamp_min(1)).mean()


class Search(BaseSearch):
    def __init__(self, model, catalog, prefix, memory=None):
        # Reuse only detached index keys in one inference session. Re-encode
        # live candidates for every request, even on a hit.
        self.cache_hit = False
        book = catalog.book
        if memory is None or model.training or torch.is_grad_enabled():
            super().__init__(model, book, prefix)
        else:
            key = (book.version, model.stamp(), prefix.device, model.initial.dtype)
            if memory.index_entry is None or memory.index_entry[0] != key:
                memory.index_entry = (key, model.build_index(book, prefix.device))
            else:
                self.cache_hit = True
            self.book, self.index = book, memory.index_entry[1]
            self.prompt = tuple(prefix.tolist())
            self.terms = tuple(dict.fromkeys(self.prompt))
            self.extra = self.packed = ()
            self.rows, self.states, self.pooled = {}, {}, {}
            self.query, self.calls = None, 0
        self.catalog = catalog
        self.pools = []
        self.bridge = ()
        self.round = 0
        self.admitted = {}
        self.focus = ()
        self.keywords = ()
        self.exact = ()
        self.groups = {}
        self.focused = {}
        for i, f in catalog.facts.items():
            self.groups.setdefault((f.subject, f.predicate), []).append(i)
        tok = catalog.codec.tok
        if tok:
            for (subject, predicate), rows in self.groups.items():
                if len(rows) > 1:
                    name = tok.decode(list(subject)).strip() + " " + tok.decode(list(predicate)).strip()
                    self.focused.setdefault(tuple(tok.encode(name)), []).extend(rows)
        self.examined = set()
        self.claim = None
        self.rivals = self.challenge_terms = ()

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
        terms = self.terms + self.extra + self.focus + self.keywords + self.challenge_terms
        found = ()
        if fetch and self.calls < 4:
            self.calls += 1
            found = self.index.fetch(terms, model.dq(self.query))
            if (self.calls == 1 or self.focus) and options.lexical and options.coverage_scale:
                # Reserve a few candidates for a full address, never match a
                # numeric substring. Only query-visible subject/predicate tokens.
                prompt = self.focus or self.catalog.prompt
                if not self.focus and self.catalog.codec.tok:
                    start, predicate, direction = intent(self.catalog, options, list(self.catalog.facts.values()))
                    if start and predicate and direction != "off":
                        prompt = start + predicate
                self.exact = tuple(
                    sorted(
                        (
                            i
                            for i, f in self.catalog.facts.items()
                            if prompt == f.subject + f.predicate
                            or prompt == f.obj + f.predicate
                            or (self.focus and prompt[: len(f.subject) + len(f.predicate)] == f.subject + f.predicate)
                        ),
                        key=lambda i: book.pages[i].uid,
                    )[:4]
                )
            found = tuple(dict.fromkeys(self.rivals + self.exact + found))[:32]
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
            observed = continuations(self.catalog, valid, options, tuple(self.rows[i] for i in valid))
            self.pools.append(
                Pool(torch.stack([scores[i] for i in valid]), observed, (), tuple(book.pages[i].uid for i in valid))
            )
        priority = raw.detach().clone()
        if options.lexical:
            boost = raw.new_tensor([self.coverage(i) + 8 * (i in self.exact) for i in candidates])
            priority += 4 * options.coverage_scale * boost
        if self.rivals:
            for i in self.rivals:
                if i in candidates:
                    priority[candidates.index(i)] = priority.max() + 1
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

        checked = [i for i in self.rivals if i in selected]
        reports = [
            self.catalog.facts[i]
            for i in self.admitted
            if i in self.catalog.facts
            and self.catalog.facts[i].subject + self.catalog.facts[i].predicate == self.challenge_terms
        ]
        trace = dict(
            contradiction=bool(checked and len({f.obj for f in reports}) > 1),
            exact=names(self.exact),
            index_hit=self.cache_hit,
            keywords=self.keywords,
            challenge=self.claim,
            rivals=names(self.rivals),
            checked=names([i for i in self.rivals if i in selected]),
            focus=self.focus,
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
