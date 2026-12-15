"""M11 selective cooperation. All interactions are local to one token and one core pass."""

from itertools import combinations
from math import sqrt

import torch
from torch import nn

from dev_slm.config import SCN_RANK, scn_layout, scn_params


class _BranchLinear(nn.Linear):
    """CUDA graph replay uses bf16 activations with autocast off and fp32 master weights."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == self.weight.dtype or torch.is_autocast_enabled(x.device.type):
            return super().forward(x)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return nn.functional.linear(x, self.weight.to(x.dtype), bias)


class CooperativeBranch(nn.Module):
    """Add a gated pairwise residual without replacing any of the SwiGLU outputs."""

    def __init__(self, d_model: int, percent: int, mode: str = "dynamic", *, d_ff: int = 1408):
        super().__init__()
        self.mode = mode
        self.layout = scn_layout(percent, mode, d_ff)
        singles, duals, quads, octos = self.layout
        if not percent:
            raise ValueError("Omit the branch for the 0% control")
        self.out = _BranchLinear(SCN_RANK, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

        if mode == "dense":
            # Same parameter count as the mixed layout. Spend the pair budget on a
            # conventional bottleneck MLP, with a rank-sized bias for odd remainders.
            budget = scn_params(d_model, percent, mode, d_ff) - 2 * SCN_RANK * d_model
            width, remainder = divmod(budget, 2 * SCN_RANK)
            assert remainder in (0, SCN_RANK)
            self.dense = nn.Sequential(
                _BranchLinear(d_model, SCN_RANK, bias=bool(remainder)),
                _BranchLinear(SCN_RANK, width, bias=False),
                nn.SiLU(),
                _BranchLinear(width, SCN_RANK, bias=False),
            )
            return

        edges = []
        start = singles
        self.blocks = []
        for size, count in ((2, duals), (4, quads), (8, octos)):
            if count:
                pairs = size * (size - 1) // 2
                self.blocks.append((count, pairs))
                for _ in range(count):
                    edges.extend(combinations(range(start, start + size), 2))
                    start += size
        assert start == d_ff
        self.register_buffer("indices", torch.tensor(edges, dtype=torch.long).T.contiguous(), persistent=False)
        self.context = _BranchLinear(d_model, SCN_RANK, bias=False)
        self.gate = _BranchLinear(SCN_RANK, len(edges))
        nn.init.constant_(self.gate.bias, -1.0)
        self.strength = nn.Parameter(torch.empty(len(edges)))
        nn.init.normal_(self.strength)
        self.joint = _BranchLinear(duals + quads + octos, SCN_RANK, bias=False)

    def gates(self, context: torch.Tensor) -> torch.Tensor:
        # A learned constant gate per edge in the static control, with identical shapes and budget.
        if self.mode == "static":
            context = torch.ones_like(context)
        return self.gate(self.context(context)).sigmoid()

    def interactions(self, features: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        bounded = features.tanh()
        left = bounded.index_select(-1, self.indices[0])
        right = bounded.index_select(-1, self.indices[1])
        edges = left * right * gates * self.strength.to(gates.dtype)
        groups = []
        offset = 0
        for count, pairs in self.blocks:
            end = offset + count * pairs
            values = edges[..., offset:end].unflatten(-1, (count, pairs))
            groups.append(values.sum(-1) / sqrt(pairs))
            offset = end
        return torch.cat(groups, dim=-1)

    def forward(self, context: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        if self.mode == "dense":
            return self.out(self.dense(context))
        return self.out(self.joint(self.interactions(features, self.gates(context))))
