"""Shifted causal matching and the explicit v6.9I read interventions."""

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import linear


def weights(ids, policy):
    if policy not in ("rows", "starts"):
        raise ValueError("unknown lookup")
    # At i the key is [i-1,i]. A visible write at j follows key [j-2,j-1].
    prev = F.pad(ids[:, :-1], (1, 0), value=-1)
    before = F.pad(prev[:, :-1], (1, 0), value=-1)
    mask = (ids[:, :, None] == prev[:, None, :]) & (prev[:, :, None] == before[:, None, :])
    rows = (mask.tril() & (before[:, None, :] >= 0)).float()
    if policy == "starts":
        starts = F.pad(before[:, :-1], (1, 0), value=-1)
        same = (starts[:, :, None] == starts[:, None, :]).float()
        rows = rows / (rows @ same).clamp_min(1)
    return rows / rows.sum(-1, keepdim=True).clamp_min(1)


class Matcher(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.match = linear(d, 64)
        self.write = linear(d, 1)

    def forward(self, x, ids, policy, blend, final_only):
        features = self.match(x)
        writes = self.write(x)
        with torch.autocast(x.device.type, enabled=False):
            q = F.normalize(features.float(), dim=-1)
            k = F.pad(q[:, :-1], (0, 0, 1, 0))
            t = x.size(1)
            pos = torch.arange(t, device=x.device)
            valid = (pos[None, :] <= pos[:, None]) & (pos[None, :] > 0)
            scores = (6 * (q @ k.transpose(-1, -2))).masked_fill(~valid, -torch.inf)
            # Keep a finite softmax on the first row, then zero its mass.
            p = scores.masked_fill((pos == 0)[:, None], 0).softmax(-1) * valid
            scale = (pos.float() + 1).sqrt()[:, None]
            native = ((p @ writes.float()) * scale).tanh()
            if policy != "learned":
                w = weights(ids, policy)
                active = w.sum(-1, keepdim=True) > 0
                if final_only:
                    active = active & (pos == t - 1)[:, None]
                lookup = ((w @ writes.float()) * scale).tanh()
                return torch.where(active, native.lerp(lookup, blend), native)
            return native
