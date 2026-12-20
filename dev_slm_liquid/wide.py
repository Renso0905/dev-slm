"""60M research model (#62). Explicit, call-local observations and visible evidence only."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.model.layers import (
    FastRMSNorm,
    RotaryEmbedding,
    TiedFactorizedEmbedding,
    TransformerBlock,
    expand_kv_heads,
)


@dataclass(frozen=True)
class Layout:
    width: int = 960
    ff: int = 2560
    kv: int = 3
    embedding: int = 256
    vocab: int = 8192
    rank: int = 0
    outer_ff: int | None = None

    def __post_init__(self):
        if min(self.width, self.ff, self.kv, self.embedding, self.vocab) <= 0 or self.width % (64 * self.kv):
            raise ValueError("Expected 64-wide heads in equal GQA groups")
        if self.outer_ff is not None and self.outer_ff <= 0:
            raise ValueError("Invalid outer FFN")
        ff = self.outer_ff or self.ff
        if self.rank < 0 or self.rank * (self.width + ff) >= self.width * ff:
            raise ValueError("Each bottleneck must save parameters")

    def parameters(self):
        d, ff = self.width, self.outer_ff or self.ff
        attention_norms = 2 * d * d + 128 * d * self.kv + 2 * d + 128
        outer = d * ff + 2 * (self.rank * (d + ff) if self.rank else d * ff)
        cell = 2 * d * 64 + 128 + 2 * 128 * 64 + 2 * 64 * 64 + 64
        lexical = self.embedding * (self.vocab + d) + 2 * d + 1
        return lexical + cell + 6 * attention_norms + 3 * (3 * d * self.ff + outer)


LAYOUTS = {
    "proposal": Layout(768, 2048, 4),
    "dense": Layout(),
    "cola": Layout(rank=384),
    # Match total parameters to the low-rank arm using narrower dense outer FFNs.
    "matched": Layout(outer_ff=1792),
}


class OuterBlock(TransformerBlock):
    """Factor only up and down. Retain the dense SwiGLU gate and all attention matrices."""

    def factor(self, rank):
        for name in ("w_up", "w_down"):
            dense = getattr(self, name)
            a = nn.Linear(dense.in_features, rank, bias=False)
            b = nn.Linear(rank, dense.out_features, bias=False)
            nn.init.normal_(a.weight, std=dense.in_features**-0.5)
            nn.init.normal_(b.weight, std=(0.5 if name == "w_down" else 1.0) / math.sqrt(rank))
            setattr(self, name, nn.Sequential(a, nn.SiLU(), b))

    def _apply_linear(self, x, name, *, use_entry_lora, ctx_gate=None):
        layer = getattr(self, name)
        if isinstance(layer, nn.Sequential):
            return layer(x)
        return super()._apply_linear(x, name, use_entry_lora=use_entry_lora, ctx_gate=ctx_gate)

    def muon_parameters(self):
        return [p for name in self._LINEAR_NAMES for p in getattr(self, name).parameters()]


class ObservationCell(nn.Module):
    """64-channel bounded multiplicative liquid state. One write per prior event."""

    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 64, bias=False)
        self.output = nn.Linear(64, width, bias=False)
        self.norm = FastRMSNorm(128)
        self.product = nn.Linear(128, 128, bias=False)
        self.candidate = nn.Linear(64, 64, bias=False)
        self.clock = nn.Linear(64, 64)
        rates = math.log(2) / torch.tensor([1.0, 4.0, 16.0, 64.0]).repeat_interleave(16)
        self.register_buffer("rates", rates, persistent=False)
        nn.init.zeros_(self.clock.weight)
        with torch.no_grad():
            self.clock.bias.copy_(rates.expm1().log())

    def forward(self, events):
        with torch.autocast(events.device.type, enabled=False):
            state = self.input.weight.new_zeros((events.size(0), 64))
            for event in self.input(events.float()).unbind(1):
                a, b = self.product(self.norm(torch.cat((event, state), -1))).chunk(2, -1)
                drive = a * b
                rate = F.softplus(self.clock(drive)).clamp(self.rates / 2, self.rates * 2)
                state = torch.lerp(state, self.candidate(drive).tanh(), -torch.expm1(-rate))
            return self.output(state)


class WideBACA(nn.Module):
    """Two Prelude blocks, three shared Core blocks per pass and one Coda."""

    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        d = layout.width
        self.embedder = TiedFactorizedEmbedding(layout.vocab, layout.embedding, d)
        self.rope = RotaryEmbedding(64)
        self.cell = ObservationCell(d)
        self.norm = FastRMSNorm(d)
        heads = dict(d_model=d, n_q_heads=d // 64, n_kv_heads=layout.kv)
        # Initialize shared matrices first, independent of the outer FFN treatment.
        self.core = nn.ModuleList(TransformerBlock(**heads, d_ff=layout.ff) for _ in range(3))
        outer = [OuterBlock(**heads, d_ff=layout.outer_ff or layout.ff) for _ in range(3)]
        self.prelude = nn.ModuleList(outer[:2])
        self.coda = outer[2]
        if layout.rank:
            for block in outer:
                block.factor(layout.rank)
        if sum(p.numel() for p in self.parameters()) != layout.parameters():
            raise ValueError("Wide model parameter mismatch")

    def parameter_groups_for_optim(self):
        blocks = [*self.prelude, *self.core, self.coda]
        matrices = [p for block in blocks for p in block.muon_parameters()]
        decay = [self.embedder.p_in.weight, *(p for p in self.cell.parameters() if p.ndim == 2)]
        assigned = {id(p) for p in matrices + decay}
        return matrices, decay, [p for p in self.parameters() if id(p) not in assigned]

    def _encode(self, ids):
        h = self.embedder.embed(ids)
        for block in self.prelude:
            h = block(h, self.rope)[0]
        return h

    def _memory(self, records):
        # Independently encode fixed-length, entirely visible records. No cross-record attention.
        b, n, t = records.shape
        features = self._encode(records.flatten(0, 1)).reshape(b, n * t, -1)
        reader = self.core[0]
        keys, values = reader.project_mem_kv(features)

        def with_null(x):
            return expand_kv_heads(F.pad(x.transpose(1, 2), (0, 0, 0, 1)), reader.n_rep)

        # Add one zero-valued null position. No persistent record table or future prompt tokens.
        bias = keys.new_zeros((b, 1, 1, n * t + 1))
        return with_null(keys), with_null(values), bias, n * t

    def forward(self, ids, *, observations=None, records=None, passes=4):
        if ids.ndim != 2 or passes < 1:
            raise ValueError("Expected a prompt batch and positive depth")
        if observations is not None and (observations.ndim != 2 or observations.size(0) != ids.size(0)):
            raise ValueError("Expected one event sequence per prompt")
        if records is not None and (records.ndim != 3 or records.size(0) != ids.size(0) or not records.numel()):
            raise ValueError("Expected complete visible records per prompt")
        anchor = self._encode(ids)
        if observations is not None:
            delta = self.cell(self.embedder.embed(observations))
            anchor = anchor + delta[:, None].to(anchor.dtype)
        memory = self._memory(records) if records is not None else None
        h = anchor
        for i in range(passes):
            if i:
                h = torch.lerp(h, anchor, 0.2)
            for j, block in enumerate(self.core):
                h = block(h, self.rope, mem_kv_bias=memory if j == 0 else None)[0]
        return self.norm(self.coda(h, self.rope)[0])
