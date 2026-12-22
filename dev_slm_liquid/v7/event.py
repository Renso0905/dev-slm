"""64-channel BACA dynamics for a completed observation, isolated from old constructors."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.liquid import Trace, regulate

from .blocks import linear, norm


class Event(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.p = linear(d, 64)
        self.o = linear(64, d)
        self.pre = norm(128)
        self.a = linear(128, 64)
        self.b = linear(128, 64)
        self.h = linear(64, 64)
        self.g = linear(32, 64)
        self.rate = nn.Linear(64, 64)
        nominal = math.log(2) / torch.tensor([1.0, 4.0, 16.0, 64.0]).repeat_interleave(16)
        self.register_buffer("nominal", nominal, persistent=False)
        with torch.no_grad():
            self.rate.bias.copy_(nominal.expm1().log())

    def forward(self, x, state, dt, trace=None, calibration=None):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Invalid event interval")
        if dt == 0:
            return state, trace
        with torch.autocast(x.device.type, enabled=False):
            u = self.p(x.detach().float())
            z = self.pre(torch.cat([u, state], -1))
            v = self.a(z) * self.b(z) * 2 * self.g(u[..., :32].detach()).sigmoid()
            v = v * torch.rsqrt(1 + v.square().mean(-1, keepdim=True))
            zero = torch.zeros_like(v)
            gain, trace = regulate(v, trace or Trace(zero, zero), True, calibration)
            rate = F.softplus(self.rate(v)).clamp(self.nominal / 2, 2 * self.nominal)
            return torch.lerp(state, self.h(gain * v).tanh(), -torch.expm1(-rate * dt)), trace
