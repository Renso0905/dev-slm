"""Three-way output with exact marginalization over matching span segmentations."""

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import linear


def spans(book, indices, enabled):
    offset = 0
    result = []
    if enabled:
        for i in indices:
            p = book.pages[i]
            for start in range(len(p.ids) - 1):
                for n in range(2, min(4, len(p.ids) - start) + 1):
                    seq = p.ids[start : start + n]
                    if min(seq) < 16 or 272 in seq:
                        break
                    result.append((offset + start, offset + start + n - 1, seq, p.uid))
            offset += len(p.ids)
    return tuple(result)


def group(mass, ids, size):
    unique, inverse = ids.unique(return_inverse=True)
    with torch.autocast(mass.device.type, enabled=False):
        totals = mass.float() @ F.one_hot(inverse, len(unique)).float()
    return mass.new_zeros(len(mass), size).index_copy(1, unique, totals)


class Decoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.end_query = linear(d, 256)
        self.end_key = linear(d, 256)
        self.span_gate = linear(d, 1)

    def routes(self, model, result, h, positions):
        vocab = F.linear(h, model.tokens.weight).float().softmax(-1)
        if result.ids.numel() == 0:
            return vocab, h.new_empty((len(h), 0)), h.new_empty((len(h), 0))
        evidence = result.evidence
        start = model.pq(h).float() @ model.pk(evidence).float().T / 16 + result.bias
        token = model.copy(h).float()
        span = self.span_gate(h).float()
        scores = torch.cat([torch.zeros_like(token), token, span], dim=-1)
        if not result.spans:
            scores = scores[:, :2]
        allowed = positions[:, None] >= result.boundary
        gates = scores.softmax(-1) * allowed
        gen = vocab * torch.where(allowed, gates[:, :1], 1)
        single = start.softmax(-1) * gates[:, 1:2]
        if not result.spans:
            return gen, single, h.new_empty((len(h), 0))
        ends = self.end_query(h).float() @ self.end_key(evidence).float().T / 16
        a, b, _, _ = zip(*result.spans, strict=True)
        path = (start[:, list(a)] + ends[:, list(b)]).float().softmax(-1)
        return gen, single, path * gates[:, 2:3]

    def probabilities(self, model, result):
        h = result.hidden
        gen, token, span = self.routes(model, result, h, torch.arange(len(h), device=h.device))
        if token.numel():
            gen = gen + group(token, result.ids, gen.size(-1))
        if span.numel():
            starts = result.ids[[s[0] for s in result.spans]]
            gen = gen + group(span, starts, gen.size(-1))
        return gen

    def choose(self, model, result, remaining):
        """Greedy by complete emitted sequence. Merge identical actions across sources."""
        if remaining < 1:
            raise ValueError("Empty decode budget")
        h = result.hidden[-1:]
        gen, token, span = self.routes(model, result, h, result.ids.new_tensor([len(result.hidden) - 1]))
        if token.numel():
            gen = gen + group(token, result.ids, gen.size(-1))
        value, index = gen[0].max(0)
        best = (int(index),)
        matched = tuple(
            dict.fromkeys(uid for uid, t in zip(result.sources, result.ids.tolist(), strict=True) if t == best[0])
        )
        if span.numel():
            totals = {}
            sources = {}
            for (_, _, seq, uid), p in zip(result.spans, span[0].tolist(), strict=True):
                if len(seq) <= remaining:
                    totals[seq] = totals.get(seq, 0) + p
                    sources.setdefault(seq, set()).add(uid)
            if totals:
                key = max(totals, key=totals.get)
                if totals[key] > float(value):
                    return key, tuple(sorted(sources[key]))
        return best, matched

    def loss(self, model, result, targets, chunk):
        if targets.shape != (len(result.hidden),) or chunk < 1:
            raise ValueError("Expected shifted targets")
        t = len(targets)
        positions = torch.arange(t, device=targets.device)
        padded = F.pad(targets, (0, 3), value=-100)
        paths = {}
        for n in range(2, 5):
            choices = [j for j, s in enumerate(result.spans) if len(s[2]) == n]
            if choices:
                paths[n] = choices, targets.new_tensor([result.spans[j][2] for j in choices])
        masses = []
        for h, p in zip(result.hidden.split(chunk), positions.split(chunk), strict=True):
            y = targets[p]
            gen, token, span = self.routes(model, result, h, p)
            one = gen.gather(1, y.clamp_min(0)[:, None]).flatten()
            one = one + (token * (y[:, None] == result.ids)).sum(-1)
            row = [torch.where(y == -100, 1.0, one)]
            for n, (choices, seqs) in paths.items():
                matches = (padded.unfold(0, n, 1)[p, None, :] == seqs).all(-1)
                row.append((span[:, choices] * matches).sum(-1))
            masses.append(torch.stack(row, dim=-1))
        probs = torch.cat(masses)
        logs = probs.clamp_min(1e-35).log().masked_fill(probs == 0, -torch.inf)
        if not paths:
            total = logs[:, 0].sum()
        else:
            dp = [logs.new_zeros(())]
            for end in range(1, t + 1):
                terms = [dp[-1] + logs[end - 1, 0]]
                for j, n in enumerate(paths, 1):
                    if end >= n:
                        terms.append(dp[-n] + logs[end - n, j])
                dp.append(torch.logsumexp(torch.stack(terms), 0))
            total = dp[-1]
        return -total / (targets != -100).sum().clamp_min(1)
