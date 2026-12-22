"""Query-conditioned role extraction, private writes and an ordered path cursor."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v71.memory import Private

from .catalog import Fact, clean, locate, request


def proposal(codec, page, logits):
    """A learned three-span partition for unparsed short positive clauses.

    Speculative roles only. Never revise durable beliefs from a neural proposal.
    """
    if codec.tok is None or codec.separator in page.ids:
        return None
    text = clean(codec.tok.decode(list(page.ids), skip_special_tokens=True))
    words = text.split()
    if (
        not 3 <= len(words) <= 16
        or any(c in text for c in ".!?;\n")
        or set(text.casefold().split()) & {"not", "no", "never", "if", "or"}
    ):
        return None
    offsets = []
    start = 0
    for word in words:
        tokens = tuple(codec.tok.encode(word))
        pos = locate(page.ids, tokens, start)
        if pos is None or not tokens:
            return None
        offsets.append(pos)
        start = pos + len(tokens)
    offsets.append(start)
    # Choose a partition at word boundaries. Soft role pooling below remains differentiable.
    prefix = F.pad(logits.detach().log_softmax(-1).cumsum(0), (0, 0, 1, 0)).cpu().tolist()

    def cost(a, b, role):
        return prefix[b][role] - prefix[a][role]

    a, d = offsets[0], offsets[-1]
    _, b, c = max(
        (cost(a, b, 0) + cost(b, c, 1) + cost(c, d, 2), b, c) for b in offsets[1:-1] for c in offsets[2:-1] if b < c
    )
    slices = ((a, b), (b, c), (c, d))
    parts = [codec.canonical(page.ids[i:j]) for i, j in slices]
    if all(parts):
        return Fact((), *parts, slices, False)
    return None


def extract(model, catalog, packed, states, q):
    facts = {}
    vectors = {}
    for i in packed:
        z = states[i]
        # Four role scores per token, each with 16 query-conditioned components.
        weights = q.float().reshape(16, -1).mean(-1).softmax(0)
        logits = model.roles(unit(z)).float().reshape(len(z), 4, 16) @ weights
        fact = catalog.facts.get(i) or proposal(catalog.codec, catalog.book.pages[i], logits)
        if fact is None:
            continue
        facts[i] = fact
        rows = []
        for j, (a, b) in enumerate(fact.slices):
            prior = logits.new_zeros(len(z))
            prior[a:b] = 4
            scores = logits[:, j] - logits[:, 3] + prior
            rows.append(unit(scores.softmax(0) @ z.float()))
        vectors[i] = tuple(rows)
    return facts, vectors


class Bank(Private):
    def forward(self, event, catalog, packed, facts, vectors, states, q):
        banks = {}
        pages = catalog.book.pages
        indices = [i for i in packed if pages[i].event_time is not None]
        if not indices:
            return torch.zeros_like(q), banks
        for i in sorted(indices, key=lambda i: (pages[i].event_time, pages[i].uid)):
            p, z = pages[i], states[i]
            if i in facts:
                s, r, value = vectors[i]
                cue = (s + r) / 2
                address = (catalog.context, facts[i].subject)
            else:
                # Unparsed prose gets its own address, never a shared first word.
                cue = value = z.mean(0)
                address = (None, p.uid)
            h, trace, matrix, last = banks.get(address, (q.new_zeros(1, 64), None, q.new_zeros(32, 16), p.event_time))
            # Time only ages previous state. Each completed observation has its own write.
            gap = p.event_time - last
            h = h * torch.exp(-event.nominal * gap)
            h, trace = event(z.mean(0, keepdim=True), h, 1, trace)
            key = F.normalize(self.key(unit(cue)).float(), dim=0)
            val = self.value(unit(value)).float().tanh()
            matrix = matrix + torch.outer(key, val - key @ matrix)
            banks[address] = (h, trace, matrix, p.event_time)
        query = F.normalize(self.query(unit(q)).float(), dim=0)
        reads = torch.stack([query @ m for _, _, m, _ in banks.values()])
        hidden = torch.cat([h for h, _, _, _ in banks.values()])
        weights = (reads.norm(dim=-1) * 4).softmax(0)
        mixed = self.out(reads) + event.o(self.post(hidden))
        return weights @ mixed.float(), banks


@dataclass(frozen=True)
class Hop:
    index: int
    reverse: int
    endpoint: tuple
    predicate: tuple
    round: int
    source: str
    tokens: tuple
    tentative: bool
    ambiguous: bool


class Path:
    def __init__(self, catalog, options):
        self.catalog = catalog
        self.options = options
        self.hops = []
        self.anchor = ()
        self.remaining = ()
        self.ordered = False

    @property
    def selected(self):
        k = self.options.target_hop
        if k is not None:
            return self.hops[k - 1] if len(self.hops) >= k else None
        return self.hops[-1] if self.hops else None

    def step(self, module, facts, vectors, q, round_index):
        mode = self.options.direction
        zero = torch.zeros_like(q)
        if mode == "off" or (self.ordered and not self.remaining):
            return zero, None
        if not self.hops:
            self.anchor, self.remaining = request(self.catalog.codec, self.catalog.prompt, list(facts.values()), mode)
            self.ordered = bool(self.remaining)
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
