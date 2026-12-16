"""M11 feature cooperation and M12 recurrent memory queries."""

from dataclasses import dataclass
from itertools import combinations
from math import sqrt

import torch
from torch import nn

from dev_slm.config import READ_RANK, SCN_RANK, scn_layout, scn_params


class _BranchLinear(nn.Linear):
    """CUDA graph replay uses bf16 activations with autocast off and fp32 master weights."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == self.weight.dtype or torch.is_autocast_enabled(x.device.type):
            return super().forward(x)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return nn.functional.linear(x, self.weight.to(x.dtype), bias)


@dataclass
class ReadState:
    """Local to one forward, across depth only. Never held on a model or KV cache."""

    value: torch.Tensor | None = None


# M13 controls are matched to the seed-1701 additive M12 branch (runs/m12_1701/additive).
# Per-element RMS of the query change on passes 1..8, from the M12 fixed-evidence probe.
NOISE_RMS = (0.0, 0.12027, 0.17398, 0.22138, 0.26294, 0.27910, 0.28293, 0.27934)
# Output-weight RMS over training, as a fraction of its final value, every 32 of 512 steps.
RAMP = (
    0.0, 0.080, 0.336, 0.542, 0.660, 0.767, 0.832, 0.859, 0.882,
    0.901, 0.924, 0.943, 0.966, 0.985, 0.992, 0.996, 1.0,
)  # fmt: skip


def branch_ramp(progress: float) -> float:
    """Additive M12 steering size at this fraction of training, by linear interpolation."""
    x = min(max(progress, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(x), len(RAMP) - 2)
    return RAMP[i] + (x - i) * (RAMP[i + 1] - RAMP[i])


class _Steer(nn.Module):
    # Training may scale the change (M13 ramp). Plain attribute: never saved, 1.0 after loading.
    scale = 1.0

    def steer(self, query: torch.Tensor, state: ReadState) -> torch.Tensor:
        if state.value is None:
            return query
        # Bound each change to one unit on the normalized pre-RoPE query scale.
        delta = self.out(state.value).tanh().to(query.dtype)
        if self.scale != 1.0:
            delta = delta * self.scale
        return query + delta.unflatten(-1, (query.size(1), query.size(-1))).transpose(1, 2)


class ReadUpdate(_Steer):
    """Use the current query and memory-only result to steer the next memory read."""

    def __init__(self, d_model: int, mode: str):
        super().__init__()
        if mode not in ("additive", "cooperative"):
            raise ValueError("Expected additive or cooperative M12 mode")
        self.mode = mode
        self.query = _BranchLinear(d_model, READ_RANK, bias=False)
        self.evidence = _BranchLinear(d_model, READ_RANK, bias=False)
        self.history = _BranchLinear(READ_RANK, READ_RANK, bias=False)
        self.out = _BranchLinear(READ_RANK, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def input_parameters(self) -> list[nn.Parameter]:
        return [self.query.weight, self.evidence.weight, self.history.weight]

    def forward(self, query: torch.Tensor, evidence: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
        q = self.query(query.transpose(1, 2).flatten(2)).tanh()
        e = evidence.transpose(1, 2).flatten(2)
        e = self.evidence(nn.functional.rms_norm(e, (e.size(-1),), eps=1e-5)).tanh()
        if previous is None:
            previous = torch.zeros_like(q)
        p = self.history(previous).tanh()
        mixed = q + e + p
        if self.mode == "cooperative":
            mixed = mixed + q * e + p * (q + e)
        update = nn.functional.rms_norm(mixed, (READ_RANK,), eps=1e-5)
        return 0.5 * (previous + update)


class ScalarReadUpdate(_Steer):
    """M13 control. Same 50,176 weights, placement and bounded output as ReadUpdate, built as a
    plain MLP of the previous pass's query and memory result: no state carried across passes and
    no per-channel combination rule."""

    mode = "scalar"

    def __init__(self, d_model: int):
        super().__init__()
        self.inp = _BranchLinear(2 * d_model, READ_RANK, bias=False)
        self.hidden = _BranchLinear(READ_RANK, READ_RANK, bias=False)
        self.out = _BranchLinear(READ_RANK, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def input_parameters(self) -> list[nn.Parameter]:
        return [self.inp.weight, self.hidden.weight]

    def forward(self, query: torch.Tensor, evidence: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
        q = query.transpose(1, 2).flatten(2)
        e = evidence.transpose(1, 2).flatten(2)
        e = nn.functional.rms_norm(e, (e.size(-1),), eps=1e-5)
        x = torch.cat([q, e.to(q.dtype)], dim=-1)
        return nn.functional.silu(self.hidden(nn.functional.silu(self.inp(x))))


class QueryNoise(nn.Module):
    """M13 control. No weights. In training mode, adds Gaussian noise to the memory query on
    passes 2..8 with the per-pass RMS of the additive M12 branch. Does nothing in eval mode."""

    mode = "noise"
    scale = 1.0

    def __init__(self):
        super().__init__()
        self.register_buffer("sigma", torch.tensor(NOISE_RMS), persistent=False)

    def steer(self, query: torch.Tensor, state: ReadState) -> torch.Tensor:
        if state.value is None or not self.training:
            return query
        bsz, heads, q_len, head_dim = query.shape
        # The state counts completed reads, so the k-th steered read uses NOISE_RMS[k].
        index = state.value[..., 0].long().clamp(max=len(NOISE_RMS) - 1)
        sigma = self.sigma[index].unsqueeze(-1) * self.scale
        noise = torch.randn(bsz, q_len, heads * head_dim, device=query.device) * sigma
        return query + noise.to(query.dtype).unflatten(-1, (heads, head_dim)).transpose(1, 2)

    def forward(self, query: torch.Tensor, evidence: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
        if previous is None:
            return query.new_ones(query.size(0), query.size(2), 1)
        return previous + 1


def make_read_update(d_model: int, mode: str) -> nn.Module:
    if mode == "noise":
        return QueryNoise()
    if mode == "scalar":
        return ScalarReadUpdate(d_model)
    return ReadUpdate(d_model, mode)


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
