"""Causal action mixture and single-version two- through twelve-token actions."""

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v71.decoder import Decoder as BaseDecoder

LIMIT = 12


def spans(book, indices, enabled):
    offset = 0
    result = []
    if enabled:
        for i in indices:
            p = book.pages[i]
            for start in range(len(p.ids) - 1):
                for n in range(2, min(LIMIT, len(p.ids) - start) + 1):
                    seq = p.ids[start : start + n]
                    if not p.uid or min(seq) < 16 or 272 in seq:
                        break
                    result.append((offset + start, offset + start + n - 1, seq, p.uid))
            offset += len(p.ids)
    return tuple(result)


def openings(vocab):
    # Seed embeddings for the two modes in the pinned tokenizer.
    return (5032, 5861) if vocab == 8192 else (vocab - 2, vocab - 1)


class Decoder(BaseDecoder):
    def alternatives(self, model, result):
        """Separate lexical distributions without extra heads or forced response tokens."""
        boundary = result.hidden[result.boundary]
        # Clarification focuses on the prompt residual unexplained by the read.
        # Abstention uses no copy action. Tie each mode to its controller row.
        query = unit(model.tokens(result.prefix).mean(0))
        observed = unit(result.evidence.mean(0)) if len(result.evidence) else torch.zeros_like(query)
        starts = result.prefix.new_tensor(openings(model.spec.vocab))
        modes = unit(model.tokens(starts)) + unit(model.control[1].weight[2:4])
        context = torch.stack((query - observed, torch.zeros_like(query)))
        states = unit(boundary + context + modes)
        return F.linear(states, model.tokens.weight).float().softmax(-1)

    def routes(self, model, result, h, positions):
        gen, single, path = super().routes(model, result, h, positions)
        # At the response boundary choose a normal answer or one of two distinct
        # vocabulary-only modes. Prefix and later tokens use the ordinary distribution.
        gate = result.action_logits.softmax(-1)
        active = (positions == result.boundary)[:, None]
        answer = torch.where(active, gate[0], 1.0)
        with torch.autocast(h.device.type, enabled=False):
            lexical = gate[1:] @ self.alternatives(model, result)
        return gen * answer + active * lexical, single * answer, path * answer

    def loss(self, model, result, targets, chunk):
        if ((targets < 0) & (targets != -100)).any() or (targets >= model.spec.vocab).any():
            raise ValueError("Invalid shifted target")
        if targets.shape != (len(result.hidden),) or chunk < 1:
            raise ValueError("Expected shifted targets")
        t = len(targets)
        positions = torch.arange(t, device=targets.device)
        padded = F.pad(targets, (0, LIMIT - 1), value=-100)
        paths = {}
        for n in range(2, LIMIT + 1):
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
