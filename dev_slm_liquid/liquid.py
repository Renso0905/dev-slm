"""Event-clock dynamics. The controller consumes detached evidence, never Core output."""

from dataclasses import dataclass
from math import log, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .architecture import DEFAULT

EXTRA = dict(U=0, S=22624, G=22720, A=22624, F=21568, BLC=22624, BACA=23648)


@dataclass(frozen=True)
class Trace:
    a: Tensor
    d: Tensor


@dataclass(frozen=True)
class Calibration:
    active: Tensor
    strong: Tensor
    maximum: Tensor

    @classmethod
    def fit(cls, products):
        observed = products.detach().float().abs()
        if observed.ndim != 2 or observed.shape[1] not in (32, 64) or not observed.isfinite().all():
            raise ValueError("Invalid training calibration")
        return cls(*(torch.quantile(observed, q, dim=0) for q in (0.60, 0.95, 1.0)))


def regulate(v, trace, qualified, calibration, habituate=True, desensitize=True):
    a, d = trace.a, trace.d
    magnitude = v.detach().abs()
    if calibration is None:
        return torch.ones_like(a), Trace(0.9 * a, 0.97 * d)
    low, high, maximum = (t.to(v.device) for t in (calibration.active, calibration.strong, calibration.maximum))
    valid = (low > 0) & (high >= low) & (maximum >= high)
    bypass = ((magnitude > maximum) & valid).any(-1, keepdim=True)
    ok = qualified & valid & ~bypass
    strong = magnitude > high
    hab = 1 - 0.25 * (ok & habituate) * a
    des = 1 - 0.40 * (ok & strong & desensitize) * d
    return (hab * des).clamp_min(0.5), Trace(
        0.90 * a + 0.10 * (ok & (magnitude > low)),
        0.97 * d + 0.03 * (ok & strong & (a >= 0.5)),
    )


@dataclass
class Step:
    h: Tensor
    trace: Trace
    product: Tensor | None = None
    gain: Tensor | None = None
    rate: Tensor | None = None
    z: Tensor | None = None
    gate: Tensor | None = None
    saturated: Tensor | None = None
    write: Tensor | None = None
    candidate: Tensor | None = None


class Liquid(nn.Module):
    matrix = False

    def initial_state(self):
        return self.P.weight.new_zeros((32, 16) if self.matrix else (self.P.out_features,))

    def __init__(self, arm="BACA", *, design=DEFAULT, d_model=256, channels=32):
        super().__init__()
        if arm not in EXTRA or arm == "U":
            raise ValueError("Unknown cell")
        self.arm = arm
        self.design = design
        if (d_model, channels) != (256, 32) and (arm, d_model, channels) != ("BACA", 512, 64):
            raise ValueError("Unsupported liquid dimensions")
        self.P = nn.Linear(d_model, channels, bias=False)
        self.O = nn.Linear(channels, d_model, bias=False)
        nn.init.xavier_uniform_(self.P.weight)
        nn.init.zeros_(self.O.weight)
        if arm == "G":
            self.gru = nn.GRUCell(32, 32)
            return
        self.norm = nn.RMSNorm(2 * channels, eps=1e-6)
        self.A = nn.Linear(2 * channels, channels, bias=False)
        self.B = nn.Linear(2 * channels, channels, bias=False)
        self.H = nn.Linear(channels, channels, bias=False)
        for layer in (self.A, self.B, self.H):
            nn.init.xavier_uniform_(layer.weight)
        nominal = log(2) / torch.tensor([1.0, 4.0, 16.0, 64.0]).repeat_interleave(channels // 4)
        self.register_buffer("nominal", nominal, persistent=False)
        if arm != "F":
            self.L = nn.Linear(channels, channels)
            nn.init.xavier_uniform_(self.L.weight, gain=0.1)
            with torch.no_grad():
                self.L.bias.copy_(nominal.expm1().log())
        if arm == "BACA":
            self.G = nn.Linear(32, channels, bias=False)
            nn.init.zeros_(self.G.weight)

    def residual(self, h):
        with torch.autocast(h.device.type, enabled=False):
            return self.O(h.float())

    def forward(
        self,
        x,
        h,
        *,
        dt=1.0,
        code=None,
        trace=None,
        qualified=False,
        calibration=None,
        habituate=True,
        desensitize=True,
        intervention=None,
    ):
        with torch.autocast(x.device.type, enabled=False):
            t = torch.as_tensor(dt, device=x.device, dtype=torch.float32)
            if not (t.isfinite() & (t >= 0)).all():
                raise ValueError("Expected finite nonnegative event intervals")
            if t.ndim == h.ndim - 1:
                t = t.unsqueeze(-1)
            u, h = self.P(x.float()), h.float()
            zero = torch.zeros_like(h)
            trace = trace or Trace(zero, zero)
            if self.arm == "G":
                return Step(torch.where(t == 0, h, self.gru(u, h)), trace)
            z = self.norm(torch.cat([u, u if self.arm == "S" else h], -1))
            a, b = self.A(z), self.B(z)
            raw = (a + b) / sqrt(2) if self.arm == "A" else a * b
            gate = (
                2 * self.G(code.float()).sigmoid() if self.arm == "BACA" and code is not None else torch.ones_like(raw)
            )
            v = gate * raw
            if getattr(self.design, "controlled", False):
                # Reduce large drives smoothly before both candidate and clock.
                # Keep the original rate bounds and learned time scales.
                v = v * torch.rsqrt(1 + v.square().mean(-1, keepdim=True))
            gain = torch.ones_like(v)
            if self.arm == "BACA":
                gain, trace = regulate(v, trace, qualified, calibration, habituate, desensitize)
            candidate = self.H(gain * v if self.design is None else v)
            logits = self.L(v) if self.arm != "F" else None
            if intervention is not None:
                candidate, logits = intervention(z, candidate, logits)
            rate = self.nominal.expand_as(v) if logits is None else F.softplus(logits)
            saturated = torch.zeros_like(rate, dtype=torch.bool)
            if self.arm == "BACA":
                saturated = (rate <= self.nominal / 2) | (rate >= self.nominal * 2)
                rate = rate.clamp(self.nominal / 2, self.nominal * 2)
            write = -torch.expm1(-rate * t)
            if self.arm == "BACA" and self.design is not None:
                # Trace gains live on product channels. Map attenuation to destination
                # channels in proportion to their absolute contribution to H.
                magnitude = v.detach().abs()
                weights = self.H.weight.detach().abs()
                total = F.linear(magnitude, weights)
                suppressed = F.linear(magnitude * (1 - gain), weights)
                write = write * (1 - (suppressed / total.clamp_min(1e-12)).clamp(0, 0.5))
            old = zero if self.arm == "S" else h
            new = torch.where(t == 0, h, torch.lerp(old, candidate.tanh(), write))
            return Step(new, trace, v, gain, rate, z, gate, saturated, write, candidate)
