"""Grouped attention with an efficient CUDA path and no implicit trainable biases."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


def linear(i, o):
    return nn.Linear(i, o, bias=False)


class Norm(nn.RMSNorm):
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


def norm(d):
    return Norm(d, eps=1e-6)


def unit(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def run(fn, *args):
    if torch.is_grad_enabled() and args[0].is_cuda:
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def rotate(x):
    t, h = x.shape[-2:]
    pos = torch.arange(t, device=x.device, dtype=torch.float)
    theta = pos[:, None] * 10000 ** (-torch.arange(0, h, 2, device=x.device, dtype=torch.float) / h)
    c, s = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
    a, b = x.chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s), -1)


class Attention(nn.Module):
    def __init__(self, s):
        super().__init__()
        d = s.width
        self.head = s.head
        self.q = linear(d, d)
        self.k = linear(d, d // 4)
        self.v = linear(d, d // 4)
        self.o = linear(d, d)
        self.qn = norm(s.head)
        self.kn = norm(s.head)
        self.pre = norm(d)

    def forward(self, x, source=None, bias=None, causal=False):
        b, t, d = x.shape
        z = self.pre(x)
        y = z if source is None else unit(source)

        def split(u):
            return u.view(b, -1, u.shape[-1] // self.head, self.head).transpose(1, 2)

        q = self.qn(split(self.q(z)))
        k = self.kn(split(self.k(y)))
        v = split(self.v(y))
        if causal:
            q, k = rotate(q), rotate(k)
        k, v = (u.repeat_interleave(4, dim=1) for u in (k, v))
        q, k = q.to(v.dtype), k.to(v.dtype)
        if bias is not None:
            # Efficient SDPA needs an aligned row stride even for a ragged evidence bank.
            n = k.size(2)
            bias = F.pad(bias.to(v.dtype), (0, -n % 8))[:, :n][:, None, None, :]
        kernel = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if q.is_cuda else nullcontext()
        with kernel:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=causal)
        return self.o(a.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, s, slots=False):
        super().__init__()
        self.causal = not slots
        self.attn = Attention(s)
        d = s.width
        f = s.slot_ff if slots else s.ff
        self.pre = norm(d)
        self.gate = linear(d, f)
        self.up = linear(d, f)
        self.down = linear(f, d)

    def forward(self, x):
        x = x + self.attn(x, causal=self.causal)
        z = self.pre(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))
