"""Balanced-style local recurrence and two independent language refinement stages."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import Block, linear, norm, unit


class Refiner(nn.Module):
    def __init__(self, s):
        super().__init__()
        d = s.width
        self.pre = norm(d)
        self.conv = nn.Conv1d(d, d, 4, groups=d, bias=False)
        self.down = linear(d, d // 2)
        self.block = Block(replace(s, width=d // 2, head=min(s.head, d // 8), ff=s.refine_ff))
        self.up = linear(d // 2, d)
        self.gate = linear(d, d // s.head)
        self.head = s.head

    def forward(self, x):
        z = self.pre(x)
        local = self.conv(F.pad(z.transpose(1, 2), (3, 0))).transpose(1, 2)
        delta = self.up(self.block(self.down(z + local)))
        return x + self.gate(z).sigmoid().repeat_interleave(self.head, -1) * delta


class Local(nn.Module):
    def __init__(self, d):
        super().__init__()
        b, u = d // 4, d // 8
        self.project = nn.Sequential(linear(d, u), norm(u))
        self.window = linear(4 * u, 2 * b)
        self.features = norm(b)
        self.step = nn.Sequential(linear(3 * b, 6 * b), nn.SiLU(), linear(6 * b, b))
        self.post = norm(b)
        self.out = linear(b, d)

    def observe(self, x):
        z = F.pad(self.project(unit(x)), (0, 0, 3, 0))
        pieces = z.unfold(1, 4, 1).transpose(-1, -2).flatten(-2)
        a, b = self.window(pieces).chunk(2, -1)
        return self.features(F.silu(a) * b)

    def forward(self, h, f, match):
        h = self.post(h + self.step(torch.cat([h, f, f * match], -1)))
        return h, self.out(h)
