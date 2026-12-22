"""Bind the requested argument before ranking edges and verify against original spans."""

import re
from dataclasses import replace

import torch
from torch.nn import functional as F

from dev_slm_liquid.v72.catalog import locate, request
from dev_slm_liquid.v72.reason import Hop
from dev_slm_liquid.v72.reason import Path as PriorPath
from dev_slm_liquid.v72.support import Support, inspect_path


def base(verb):
    irregular = {"has": "have", "does": "do", "is": "be", "are": "be"}
    if verb in irregular:
        return irregular[verb]
    if verb.endswith("ies"):
        return verb[:-3] + "y"
    if verb.endswith(("ches", "shes", "sses", "xes", "zes", "oes")):
        return verb[:-2]
    return verb.removesuffix("s")


def intent(catalog, options, facts):
    codec, prompt = catalog.codec, catalog.prompt
    tok = codec.tok
    mode = options.direction
    # Unmarked chains consume subject -> object. An explicit reverse control
    # can disambiguate a bare chain, never reverse a grammatical question.
    if mode == "off":
        return (), (), mode
    if tok:
        text = tok.decode(list(prompt)).strip(" .?!")
        if re.match(r"^(who|what|which|where|when|why|how)\b", text):
            candidates = []
            for f in facts:
                s, r, o = (tok.decode(list(ids)).strip() for ids in (f.subject, f.predicate, f.obj))
                head, _, tail = r.partition(" ")
                root = (base(head) + " " + tail).strip()
                for wh in ("who", "what", "which"):
                    for article in ("", "the "):
                        if text == f"{wh} {r} {article}{o}":
                            candidates.append((f.obj, f.predicate, "reverse"))
                        if text in (
                            f"{wh} does {article}{s} {root}",
                            f"{wh} do {article}{s} {root}",
                            f"{wh} {r} is {article}{s}",
                            f"{wh} {r} are {article}{s}",
                        ):
                            candidates.append((f.subject, f.predicate, "forward"))
                        if r in ("is", "are") and text == f"{wh} {r} {article}{s}":
                            candidates.append((f.subject, f.predicate, "forward"))
                        if (
                            wh == "what"
                            and r in ("is in", "is located in", "lives in")
                            and text in (f"where is {article}{s}", f"where does {article}{s} live")
                        ):
                            candidates.append((f.subject, f.predicate, "forward"))
            if len(set(candidates)) != 1:
                return (), (), "off"
            start, predicate, direction = candidates[0]
            if mode not in ("learned", direction):
                return (), (), "off"
            return start, predicate, direction
        if re.match(r"^(does|did|is|are|do|can|could|if|not)\b", text):
            return (), (), "off"
    direction = "reverse" if mode == "reverse" else "forward"
    anchor, suffix = request(codec, prompt, facts, direction)
    if anchor:
        prefix = prompt[: locate(prompt, anchor)]
        if (
            prefix
            and prefix != catalog.context[0]
            and (not tok or tok.decode(list(prefix)).strip() not in ("the", "a", "an"))
        ):
            return (), (), "off"
    return anchor, suffix, direction


class Path(PriorPath):
    def __init__(self, catalog, options):
        super().__init__(catalog, options)
        self.start = ()
        self.predicates = ()
        self.mode = options.direction
        self.requested = options

    def step(self, module, facts, vectors, q, round_index):
        if not self.hops:
            self.start, self.predicates, self.mode = intent(self.catalog, self.requested, list(facts.values()))
            self.options = replace(self.requested, direction=self.mode)
            self.anchor = self.start
            self.remaining = self.predicates
            self.ordered = bool(self.remaining)
        mode = self.options.direction
        zero = torch.zeros_like(q)
        if mode == "off" or (self.ordered and not self.remaining):
            return zero, None
        endpoint = self.hops[-1].endpoint if self.hops else self.anchor
        if not endpoint:
            return zero, None
        edges = []
        for i, f in facts.items():
            if self.ordered and self.remaining[: len(f.predicate)] != f.predicate:
                continue
            if not self.ordered and any(h.index == i for h in self.hops):
                continue
            s, r, o = vectors[i]
            src, rel, dst = module.source(s), module.relation(r), module.target(o)
            for j, (start, end, key, val) in enumerate(((f.subject, f.obj, src, dst), (f.obj, f.subject, dst, src))):
                if (
                    start != endpoint
                    or mode not in ("learned", ("forward", "reverse")[j])
                    or (self.hops and self.hops[-1].index == i and self.hops[-1].reverse != j)
                ):
                    continue
                edges.append((i, j, end, key + rel, val + rel))
        if not edges:
            return zero, None
        if self.ordered:
            longest = max(len(facts[e[0]].predicate) for e in edges)
            edges = [e for e in edges if len(facts[e[0]].predicate) == longest]
        ids, dirs, ends, keys, values = zip(*edges, strict=True)
        logits = 4 * F.cosine_similarity(torch.stack(keys).float(), module.query(q).float(), dim=-1)
        logits = logits + module.direction(q)[list(dirs)]
        scores = F.pad(logits, (0, 1)).softmax(0)[:-1]
        chosen = int(scores.detach().argmax())
        i, j = ids[chosen], dirs[chosen]
        f = facts[i]
        page = self.catalog.book.pages[i]
        a, b = f.slices[0 if j else 2]
        hop = Hop(
            i,
            j,
            ends[chosen],
            f.predicate,
            round_index,
            page.uid,
            page.ids[a:b],
            i not in self.catalog.facts or (f.subject, f.predicate) in self.catalog.unsettled,
            len(set(ends)) > 1,
        )
        self.hops.append(hop)
        self.remaining = self.remaining[len(f.predicate) :]
        # Use exactly the traversed edge in the forward path and a soft gradient for ranking.
        soft = scores @ torch.stack(values).float()
        read = values[chosen].float() + (soft - soft.detach())
        return module.out(read), hop

    def support(self):
        check = inspect_path(self)
        if not check.sufficient:
            return check
        current = self.start
        remaining = self.predicates
        for hop in self.hops:
            fact = self.catalog.facts.get(hop.index)
            if fact is None or hop.reverse != int(self.mode == "reverse"):
                return Support(False, "unsupported direction")
            source, dest = (fact.obj, fact.subject) if hop.reverse else (fact.subject, fact.obj)
            if source != current or dest != hop.endpoint or hop.predicate != fact.predicate:
                return Support(False, "broken chain")
            if self.ordered and remaining[: len(fact.predicate)] != fact.predicate:
                return Support(False, "unsupported predicate")
            if len(self.catalog.alternatives[hop.reverse, source, fact.predicate if self.ordered else ()]) > 1:
                return Support(False, "ambiguous evidence")
            remaining = remaining[len(fact.predicate) :]
            current = dest
            if hop == self.selected:
                break
        return check
