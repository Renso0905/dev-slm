"""Every token reads earlier passes at the same position, never future context."""

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import linear, unit


class Features(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.depth_q, self.depth_k = linear(d, 32), linear(d, 32)
        self.pairs, self.combine = linear(d, 96), linear(32, d)
        self.down, self.context, self.up = linear(d, 32), linear(d, 32), linear(32, d)
        self.liquid_in, self.liquid_out = linear(d, 32), linear(32, d)
        self.emit_q, self.emit_k = linear(d, 16), linear(d, 16)

    def forward(self, x, anchor, history, options):
        if options.depth and history:
            values = torch.stack([anchor, *history], 0)
            # An explicit next-pass query over the anchor and previous outputs.
            scores = (self.depth_q(unit(x))[None] * self.depth_k(unit(values))).float().sum(-1, keepdim=True) / 32**0.5
            x = x + 0.25 * (scores.softmax(0) * (values - x)).sum(0)
        z = unit(x)
        if options.cooperation:
            a, b, g = self.pairs(z).chunk(3, -1)
            x = x + self.combine(a.tanh() * b.tanh() * g.sigmoid())
        if options.adapter:
            # Conditional rank-32 weight delta, modulated by the causal state change.
            condition = unit(x - anchor) if history else unit(anchor)
            x = x + 0.25 * self.up(self.down(z) * self.context(condition).tanh())
        return x

    def feedback(self, state):
        return self.liquid_out(self.liquid_in(unit(state)).tanh()).float()

    def emit(self, h, endpoint):
        # A learned mixture, bounded away from a forced answer.
        return (1.25 + 2 * F.cosine_similarity(self.emit_q(h).float(), self.emit_k(endpoint).float(), dim=-1)).sigmoid()
