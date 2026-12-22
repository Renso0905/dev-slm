"""Transient private state reconstructed exclusively from a bounded evidence pack."""

import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import linear, norm, unit


def contains(tokens, term):
    return any(tokens[i : i + len(term)] == term for i in range(len(tokens) - len(term) + 1))


def fields(tokens, separator):
    """Parse visible [context|]subject|relation|object. No hidden supervision."""
    split = [-1, *(i for i, t in enumerate(tokens) if t == separator), len(tokens)]
    if len(split) not in (4, 5):
        return None
    parts = tuple(tokens[a + 1 : b] for a, b in zip(split, split[1:]))
    if not all(parts):
        return None
    return parts if len(parts) == 4 else ((), *parts)


@dataclass
class Beliefs:
    active: tuple = ()
    branches: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    switches: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    surprises: list = field(default_factory=list)
    retained: tuple = ()


def resolve(book, packed, prompt, separator):
    """Rebuild in clock order. A repeated read of a UID never confirms itself."""
    result = Beliefs()
    plain = set()
    implicit = ()
    ordered = sorted(packed, key=lambda i: (book.pages[i].event_time or 0, book.pages[i].uid))
    for i in ordered:
        p = book.pages[i]
        if p.event_time is not None and (not math.isfinite(p.event_time) or p.event_time < 0):
            raise ValueError("Invalid observation time")
        fact = fields(p.ids, separator)
        if fact:
            result.facts[i] = fact
        if not fact or p.event_time is None:
            plain.add(i)
            continue
        ctx, s, r, o = fact
        if not ctx:
            ctx = implicit
        branch = result.branches.setdefault(ctx, {})
        if result.active != ctx:
            result.switches.append(ctx)
            result.active = ctx
        key = (s, r)
        old = branch.get(key, [])
        conflict = old and result.facts[old[-1]][-1] != o
        pending = result.pending.setdefault(ctx, {})
        if not conflict:
            pending.pop(key, None)
            branch[key] = [*old, i]
            continue
        result.surprises.append(i)
        last = pending.get(key)
        if last is not None and result.facts[last][-1] == o:
            branch[key] = [last, i]
            pending.pop(key)
        else:
            pending[key] = i
            # Two different cues changing together suggest a regime change.
            # Reinstate a matching prior regime if one exists, otherwise fork.
            if ctx == implicit and len(pending) >= 2:
                previous = next(
                    (
                        name
                        for name, rows in result.branches.items()
                        if (not name or name[0] < 0)
                        and name != ctx
                        and all(
                            k in rows and result.facts[rows[k][-1]][-1] == result.facts[j][-1]
                            for k, j in pending.items()
                        )
                    ),
                    None,
                )
                implicit = previous if previous is not None else (-len(result.branches),)
                destination = result.branches.setdefault(implicit, branch.copy())
                destination.update({k: [j] for k, j in pending.items()})
                pending.clear()
                result.active = implicit
                result.switches.append(implicit)
    # Explicit visible context cues can recall a prior branch.
    matches = [ctx for ctx in result.branches if ctx and contains(prompt, ctx)]
    if len(matches) == 1 and result.active != matches[0]:
        result.active = matches[0]
        result.switches.append(result.active)
    for rows in result.branches.get(result.active, {}).values():
        plain.update(rows)
    result.retained = tuple(i for i in packed if i in plain)
    return result


class Private(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.key = linear(d, 32)
        self.query = linear(d, 32)
        self.value = linear(d, 16)
        self.out = linear(16, d)
        self.post = norm(64)

    def forward(self, event, book, beliefs, states, q):
        banks = {}
        pages = book.pages
        indices = [i for i in beliefs.retained if pages[i].event_time is not None]
        if not indices:
            return torch.zeros_like(q), banks
        for i in sorted(indices, key=lambda i: (pages[i].event_time, pages[i].uid)):
            p, z = pages[i], states[i]
            fact = beliefs.facts.get(i)
            if fact:
                ctx, subject, rel, obj = fact
                offset = len(ctx) + 1 if ctx else 0
                cue = z[offset : offset + len(subject) + 1 + len(rel)].mean(0)
                value = z[-len(obj) :].mean(0)
                address = (beliefs.active, subject)
            else:
                cue, value, address = z[0], z.mean(0), ((), p.ids[:1])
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


class Binding(nn.Module):
    """Follow directed edges by shared visible endpoints, one hop per round."""

    def __init__(self, d):
        super().__init__()
        b = d // 4
        self.source, self.relation, self.target, self.query = (linear(d, b) for _ in range(4))
        self.direction = linear(d, 2)
        self.out = linear(b, d)

    def forward(self, beliefs, states, q, prompt, bridge, used, mode):
        edges = []
        for i in beliefs.retained:
            if i not in beliefs.facts or i in used:
                continue
            ctx, s, r, o = beliefs.facts[i]
            z = states[i]
            a = len(ctx) + 1 if ctx else 0
            b = a + len(s) + 1
            src = self.source(unit(z[a : b - 1].mean(0)))
            rel = self.relation(unit(z[b : b + len(r)].mean(0)))
            dst = self.target(unit(z[-len(o) :].mean(0)))
            for j, (start, end, key, val) in enumerate(((s, o, src, dst), (o, s, dst, src))):
                if mode not in ("learned", ("forward", "reverse")[j]):
                    continue
                if start == bridge if bridge else contains(prompt, start):
                    edges.append((i, j, end, key + rel, val + rel))
        if not edges:
            return torch.zeros_like(q), bridge, None
        ids, dirs, ends, keys, vals = zip(*edges, strict=True)
        logits = 4 * F.cosine_similarity(torch.stack(keys).float(), self.query(q).float(), dim=-1)
        logits = logits + self.direction(q)[list(dirs)]
        # A null option keeps the score trainable even for a single legal edge.
        weights = F.pad(logits, (0, 1)).softmax(0)[:-1]
        best = int(weights.detach().argmax())
        read = self.out(weights @ torch.stack(vals).float())
        return read, ends[best], (ids[best], dirs[best])
