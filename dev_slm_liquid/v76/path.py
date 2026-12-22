"""Bounded alternative paths over admitted facts and a parallel soft relational read."""

import re
from copy import copy
from dataclasses import replace

import torch
from torch.nn import functional as F

from dev_slm_liquid.v72.reason import Hop
from dev_slm_liquid.v72.support import Support
from dev_slm_liquid.v73.direction import base
from dev_slm_liquid.v75.semantics import resolve as original


def intent(catalog, options, facts):
    query = copy(catalog)
    tok = catalog.codec.tok
    if tok and catalog.lexicon:
        text = tok.decode(list(query.prompt))
        for alias, target in sorted(catalog.lexicon.items(), key=lambda p: -len(p[0])):
            a, b = tok.decode(list(alias)), tok.decode(list(target))
            # Rewrite predicate positions only. A predicate alias can also be a name.
            if re.match(r"^(who|what|which) (does|do) ", text):
                text = re.sub(r"\b" + re.escape(base(a)) + r"$", lambda _: base(b), text)
            elif re.match(r"^(who|what|which) ", text):
                text = re.sub(r"^((?:who|what|which) )" + re.escape(a) + r"(?= )", lambda m: m[1] + b, text)
            elif not re.match(r"^(where|when|why|how) ", text):
                names = (tok.decode(list(node)) for f in facts for node in (f.subject, f.obj))
                anchor = max((n for n in names if text.startswith(n + " ")), key=len, default="")
                if anchor:
                    text = anchor + re.sub(r"(?<!\w)" + re.escape(a) + r"(?!\w)", lambda _: b, text[len(anchor) :])
        query.prompt = tuple(tok.encode(text))
    if options.directions:
        options = replace(options, directions=(), direction=options.directions[0])
    return original(query, options, facts)


def neural_read(module, vectors, q):
    if not vectors:
        return torch.zeros_like(q)
    s, r, o = (torch.stack(t) for t in zip(*vectors.values(), strict=True))
    a, b, rel = module.source(s), module.target(o), module.relation(r)
    keys = torch.cat([a + rel, b + rel])
    values = torch.cat([b + rel, a + rel])
    scores = 6 * F.cosine_similarity(keys.float(), module.query(q).float(), dim=-1)
    scores = scores + module.direction(q).float().repeat_interleave(len(s))
    # Null attention and parallel, differentiable source–relation–destination read.
    mass = F.pad(scores, (0, 1)).softmax(0)[:-1]
    return module.out(mass @ values.float())


class Path:
    def __init__(self, catalog, options):
        self.catalog, self.options = catalog, options
        self.facts = {}
        self.vectors = {}
        self.hops = ()
        self.ordered = False
        self.remaining = ()
        self.bridge = ()
        self.alternatives = ()
        self.backtracks = 0
        self.priorities = {}
        self.check = Support(False, "no anchored path")

    @property
    def selected(self):
        return (
            self.hops[-1]
            if self.hops and (self.options.target_hop is None or len(self.hops) == self.options.target_hop)
            else None
        )

    def support(self):
        return self.check

    def step(self, module, facts, vectors, q, round_index):
        opts = self.options
        self.facts.update(facts)
        self.vectors.update(vectors)
        soft = (
            neural_read(module, vectors, q) if opts.neural_binding and opts.direction != "off" else torch.zeros_like(q)
        )
        if not opts.traversal:
            return soft, None
        start, suffix, mode = intent(self.catalog, opts, list(self.facts.values()))
        if not start or mode == "off":
            self.check = Support(False, "no anchored path")
            self.hops = ()
            return soft, None
        self.ordered = bool(suffix)
        maximum = opts.target_hop or opts.rounds
        beam = [(0.0, (), start, suffix)]
        complete = []
        dead = []
        pages = self.catalog.book.pages
        for depth in range(min(maximum, round_index + 1)):
            next_beam = []
            direction = opts.directions[depth] if depth < len(opts.directions) else mode
            rev = int(direction == "reverse")
            for score, history, node, rest in beam:
                edges = []
                for i, f in self.facts.items():
                    src, end = (f.obj, f.subject) if rev else (f.subject, f.obj)
                    if src != node or (self.ordered and rest[: len(f.predicate)] != f.predicate):
                        continue
                    if (not self.ordered and any(h.index == i for h in history)) or (
                        history and history[-1].index == i and history[-1].reverse != rev
                    ):
                        continue
                    edges.append((i, end))
                if not edges:
                    if history:
                        dead.append((score, history, node, rest))
                    continue
                size = max(len(self.facts[i].predicate) for i, _ in edges)
                for i, end in edges:
                    f = self.facts[i]
                    if self.ordered and len(f.predicate) != size:
                        continue
                    s, r, o = self.vectors[i]
                    key = (module.target(o) if rev else module.source(s)) + module.relation(r)
                    gain = (
                        float(F.cosine_similarity(key.float(), module.query(q).float(), dim=0).detach())
                        if opts.neural_binding
                        else 0.0
                    )
                    gain += self.priorities.get((i, rev), 0.0)
                    a, b = f.slices[0 if rev else 2]
                    tentative = i not in self.catalog.facts or (f.subject, f.predicate) in self.catalog.unsettled
                    hop = Hop(i, rev, end, f.predicate, depth, pages[i].uid, pages[i].ids[a:b], tentative, False)
                    tail = rest[len(f.predicate) :]
                    branch = (score + gain, (*history, hop), end, tail)
                    if (self.ordered and not tail and opts.target_hop is None) or depth + 1 == maximum:
                        complete.append(branch)
                    else:
                        next_beam.append(branch)
            # Collapse redundant reports before truncation. Re-expand from the
            # root each round so a better-scoring dead end can be undone.
            best = {}
            for item in sorted(next_beam, key=lambda p: (-p[0], p[1][-1].source)):
                best.setdefault((item[2], item[3]), item)
            beam = list(best.values())[: opts.branches]
            if not beam:
                break
        candidates = complete or beam or dead
        if not candidates:
            self.check = Support(False, "no anchored path")
            self.hops = ()
            return soft, None
        candidates.sort(key=lambda p: (-len(p[1]), -p[0], p[1][-1].source))
        _, hops, end, remaining = candidates[0]
        self.alternatives = tuple(tuple(h.source for h in c[1]) for c in candidates[: opts.branches])
        self.bridge = tuple(dict.fromkeys(t for c in candidates[: opts.branches] for t in c[2]))
        self.backtracks += int(bool(self.hops and hops[: len(self.hops)] != self.hops))
        self.hops, self.remaining = hops, remaining
        last = hops[-1]
        # Unknown alternatives outside all observed packs cannot be declared dead.
        ambiguous = len({p[2] for p in candidates if len(p[1]) == len(hops)}) > 1
        for j, h in enumerate(hops):
            f = self.facts[h.index]
            node = f.obj if h.reverse else f.subject
            predicate = f.predicate if self.ordered else ()
            possible = self.catalog.alternatives.get((h.reverse, node, predicate), set())
            if len(possible) > 1:
                seen = {
                    (z.subject if h.reverse else z.obj)
                    for i, z in self.facts.items()
                    if i in self.catalog.facts
                    and (z.obj if h.reverse else z.subject) == node
                    and (not predicate or z.predicate == predicate)
                }
                if j == len(hops) - 1 or not possible <= seen or len(possible) > opts.branches:
                    ambiguous = True
        # Inspect only the authorized graph, as a veto. No unadmitted source
        # may furnish the answer or enter the predictor through this check.
        frontier = {start}
        for h in hops:
            next_nodes = set()
            for node in frontier:
                predicate = h.predicate if self.ordered else ()
                possible = self.catalog.alternatives.get((h.reverse, node, predicate), ())
                next_nodes.update(possible)
                # Pending alternatives cannot establish a unique path.
                if any(
                    (not predicate or rel == predicate) and (h.reverse or subject == node)
                    for subject, rel in self.catalog.unsettled
                ):
                    ambiguous = True
                if len(next_nodes) > opts.branches:
                    ambiguous = True
                    break
            frontier = next_nodes
            if ambiguous:
                break
        if self.ordered and opts.target_hop is None and not self.catalog.unique(start, suffix, mode, opts):
            ambiguous = True
        if frontier != {end}:
            ambiguous = True
        if self.selected is None or (remaining and opts.target_hop is None):
            self.check = Support(False, "incomplete path")
        elif any(h.tentative for h in hops):
            self.check = Support(False, "unconfirmed evidence")
        elif ambiguous:
            self.check = Support(False, "ambiguous evidence")
        elif not last.source or not last.tokens or any(t < 16 or t == 272 for t in last.tokens):
            self.check = Support(False, "unsafe span")
        else:
            self.check = Support(True, "supported", last.tokens, tuple(h.source for h in hops))
        s, r, o = self.vectors[last.index]
        value = module.source(s) if last.reverse else module.target(o)
        hard = module.out(value + module.relation(r))
        return hard + soft, last
